#!/usr/bin/env python3
"""
Build a deduplicated, label-cleaned dataset (dataset_clean) from raw agri_data.

Guarantees:
- Source directories (archive/agri_data/data and dataset_final) are strictly read-only.
- Original filenames (e.g., agri_0_1494.jpeg) are never renamed.
- Every near-duplicate / augmented clone group contributes exactly 1 representative image.
- Group labels combine verified audit corrections (label_corrections.csv) and majority vote.
- Ambiguous (tie / conflicting correction) groups halt build unless resolved via --overrides.
- Clean representatives are split 80/20 stratified with random_state=42.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split


CLASS_MAP = {"0": "crop", "1": "weed"}
ANCHOR_PAIRS = [
    ("agri_0_1082.jpeg", "agri_0_3471.jpeg"),
    ("agri_0_106.jpeg", "agri_0_6679.jpeg"),
    ("agri_0_1835.jpeg", "agri_0_1146.jpeg"),
    ("agri_0_1168.jpeg", "agri_0_9376.jpeg"),
]


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def numeric_id(filename: str) -> int:
    m = re.search(r"(\d+)(?=\.[^.]+$)", filename)
    return int(m.group(1)) if m else 10**9


def load_raw_records(data_dir: Path, dataset_final_dir: Path) -> list[dict]:
    """Read all raw jpeg+txt pairs and cross-check against dataset_final."""
    jpegs = sorted(
        [p.name for p in data_dir.iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png")]
    )
    final_map: dict[str, tuple[str, str]] = {}
    if dataset_final_dir.is_dir():
        for split in ("train", "test"):
            for cls in ("crop", "weed"):
                folder = dataset_final_dir / split / cls
                if not folder.is_dir():
                    continue
                for p in folder.iterdir():
                    if p.is_file():
                        final_map[p.name] = (split, cls)

    records = []
    mismatches = []
    mixed_class_files = []
    for fname in jpegs:
        stem = Path(fname).stem
        txt_path = data_dir / f"{stem}.txt"
        if not txt_path.is_file():
            raise FileNotFoundError(f"Missing label file: {txt_path}")
        lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        tokens = [ln.split()[0] for ln in lines]
        first_token = tokens[0]
        raw_label = CLASS_MAP[first_token]
        unique_classes = sorted({CLASS_MAP[t] for t in tokens})
        if len(unique_classes) > 1:
            mixed_class_files.append((fname, tokens))

        final_split, final_label = final_map.get(fname, ("", ""))
        if final_label and final_label != raw_label:
            mismatches.append((fname, raw_label, final_split, final_label))

        records.append(
            {
                "filename": fname,
                "path": str(data_dir / fname),
                "raw_label": raw_label,
                "txt_tokens": tokens,
                "is_mixed_txt": len(unique_classes) > 1,
                "dataset_final_split": final_split,
                "dataset_final_label": final_label,
            }
        )

    print(f"[INFO] Loaded {len(records)} raw images from {data_dir}")
    print(f"[INFO] Cross-checked against dataset_final: {len(final_map)} files indexed, {len(mismatches)} label mismatches")
    if mismatches:
        for m in mismatches[:10]:
            print(f"       MISMATCH: {m}")
    print(f"[INFO] Mixed-class YOLO txt files ({len(mixed_class_files)}): {[x[0] for x in mixed_class_files]}")
    return records


def load_corrections(csv_path: Path) -> dict[str, dict]:
    corrections: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fname = row["filename"].strip()
            corrections[fname] = {
                "dataset_final_split": row["dataset_final_split"].strip(),
                "dataset_final_label": row["dataset_final_label"].strip(),
                "verified_label": row["verified_label"].strip(),
                "note": row.get("note", "").strip(),
            }
    print(f"[INFO] Loaded {len(corrections)} verified label corrections from {csv_path}")
    return corrections


def load_overrides(csv_path: Path | None) -> dict[str, dict]:
    if not csv_path or not csv_path.is_file():
        return {}
    overrides: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["member_filename"].strip()
            overrides[key] = {
                "resolved_label": row["resolved_label"].strip(),
                "note": row.get("note", "").strip(),
            }
    print(f"[INFO] Loaded {len(overrides)} manual group overrides from {csv_path}")
    return overrides


def compute_signatures(records: list[dict]) -> tuple[np.ndarray, list[np.ndarray], list[list[np.ndarray]], np.ndarray]:
    """
    Compute per-image signatures:
    1) Normalized 3D HSV histogram (16x8x8 = 1024 bins, L1-normalized) for D4-invariant color distance.
    2) Center-cropped 32x32 grayscale patch (float32) + 8 D4-transformed 24x24 center templates for
       shift-tolerant (+/-4px at 32x32 ~ +/-64px at 512x512) and brightness/contrast-invariant NCC.
    3) Border gradient energy score (higher = less border-replication augmentation artifact).
    """
    n = len(records)
    hists = np.zeros((n, 16 * 8 * 8), dtype=np.float32)
    patches_32: list[np.ndarray] = []
    templates_d4: list[list[np.ndarray]] = []
    border_scores = np.zeros(n, dtype=np.float64)

    for i, rec in enumerate(records):
        img = cv.imread(rec["path"])
        if img is None:
            raise RuntimeError(f"Failed to read image: {rec['path']}")

        # 1) HSV 3D histogram on 128x128 resize
        small = cv.resize(img, (128, 128))
        hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
        hist = cv.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist /= hist_sum
        hists[i] = hist

        # 2) Center 80% crop -> 32x32 grayscale for shift+D4 NCC
        gray_full = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        h, w = gray_full.shape
        my, mx = int(h * 0.10), int(w * 0.10)
        crop = gray_full[my : h - my, mx : w - mx]
        p32 = cv.resize(crop, (32, 32), interpolation=cv.INTER_AREA).astype(np.float32)
        patches_32.append(p32)

        # Inner 24x24 crop rotated/flipped into 8 D4 variants (allows +/-4px shift inside 32x32)
        inner = p32[4:28, 4:28]
        d4 = []
        for k in range(4):
            r = np.rot90(inner, k)
            d4.append(np.ascontiguousarray(r))
            d4.append(np.ascontiguousarray(np.fliplr(r)))
        templates_d4.append(d4)

        # 3) Border replication score on outer 20px strips
        g = gray_full.astype(np.float32)
        strip = 20
        top_diff = np.mean(np.abs(np.diff(g[:strip, :], axis=0)))
        bot_diff = np.mean(np.abs(np.diff(g[-strip:, :], axis=0)))
        left_diff = np.mean(np.abs(np.diff(g[:, :strip], axis=1)))
        right_diff = np.mean(np.abs(np.diff(g[:, -strip:], axis=1)))
        # Min of opposite strip pairs penalizes even 1-axis border replication strongly
        border_scores[i] = float(min(top_diff, bot_diff, left_diff, right_diff))

    return hists, patches_32, templates_d4, border_scores


def compute_d4_shift_sim(p32_a: np.ndarray, d4_b: list[np.ndarray]) -> float:
    best = -1.0
    for tmpl in d4_b:
        res = cv.matchTemplate(p32_a, tmpl, cv.TM_CCOEFF_NORMED)
        val = float(res.max())
        if val > best:
            best = val
    return best


def compute_pairwise_candidates(
    hists: np.ndarray,
    patches_32: list[np.ndarray],
    templates_d4: list[list[np.ndarray]],
    hist_prefilter: float,
) -> tuple[np.ndarray, list[tuple[int, int, float, float]]]:
    """
    Compute full L1/2 HSV histogram distance matrix and evaluate exact D4+shift NCC
    on all candidate pairs with hist_dist <= hist_prefilter.
    """
    n = hists.shape[0]
    hist_dists = np.zeros((n, n), dtype=np.float32)
    # Chunked L1/2 distance to stay memory-friendly
    chunk = 100
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        diff = np.abs(hists[i0:i1, None, :] - hists[None, :, :]).sum(axis=2) * 0.5
        hist_dists[i0:i1] = diff

    iu, ju = np.triu_indices(n, k=1)
    cand_mask = hist_dists[iu, ju] <= hist_prefilter
    cand_i = iu[cand_mask]
    cand_j = ju[cand_mask]
    print(f"[INFO] Candidate pairs with hist_dist <= {hist_prefilter:.3f}: {len(cand_i)} / {len(iu)}")

    scored_pairs: list[tuple[int, int, float, float]] = []
    for i, j in zip(cand_i.tolist(), cand_j.tolist()):
        hd = float(hist_dists[i, j])
        sim_ab = compute_d4_shift_sim(patches_32[i], templates_d4[j])
        sim_ba = compute_d4_shift_sim(patches_32[j], templates_d4[i])
        sim = max(sim_ab, sim_ba)
        scored_pairs.append((i, j, hd, sim))

    return hist_dists, scored_pairs


def build_groups(
    records: list[dict],
    scored_pairs: list[tuple[int, int, float, float]],
    hist_thresh: float,
    sim_thresh: float,
) -> tuple[list[list[int]], list[tuple[int, int, float, float]]]:
    uf = UnionFind(len(records))
    accepted_edges: list[tuple[int, int, float, float]] = []
    for i, j, hd, sim in scored_pairs:
        if hd <= hist_thresh and sim >= sim_thresh:
            uf.union(i, j)
            accepted_edges.append((i, j, hd, sim))

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(records)):
        comp_map[uf.find(idx)].append(idx)

    # Sort groups deterministically by minimum numeric ID of their members
    groups = sorted(
        [sorted(members, key=lambda idx: numeric_id(records[idx]["filename"])) for members in comp_map.values()],
        key=lambda g: numeric_id(records[g[0]]["filename"]),
    )
    return groups, accepted_edges


def decide_group_labels(
    records: list[dict],
    groups: list[list[int]],
    border_scores: np.ndarray,
    corrections: dict[str, dict],
    overrides: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    """Assign label and representative to each group; flag ties/conflicts as ambiguous."""
    group_entries: list[dict] = []
    ambiguous: list[dict] = []

    for gid, member_idxs in enumerate(groups, start=1):
        members = [records[idx] for idx in member_idxs]
        fnames = [m["filename"] for m in members]
        votes = Counter(m["raw_label"] for m in members)
        votes_crop = votes.get("crop", 0)
        votes_weed = votes.get("weed", 0)

        # Check manual overrides first
        applied_overrides = [
            (fn, overrides[fn]["resolved_label"], overrides[fn]["note"])
            for fn in fnames
            if fn in overrides
        ]
        applied_corrs = [
            (fn, corrections[fn]["verified_label"], corrections[fn]["note"])
            for fn in fnames
            if fn in corrections
        ]

        decision_rule = ""
        final_label = ""
        is_ambiguous = False

        if applied_overrides:
            ov_labels = {x[1] for x in applied_overrides}
            if len(ov_labels) == 1:
                final_label = next(iter(ov_labels))
                decision_rule = "manual_override"
            else:
                is_ambiguous = True
                decision_rule = "conflicting_manual_override"
        elif applied_corrs:
            corr_labels = {x[1] for x in applied_corrs}
            if len(corr_labels) == 1:
                final_label = next(iter(corr_labels))
                decision_rule = "verified_correction"
            else:
                is_ambiguous = True
                decision_rule = "conflicting_verified_corrections"
        else:
            if votes_crop > votes_weed:
                final_label = "crop"
                decision_rule = "majority_vote" if votes_weed > 0 else "unanimous"
            elif votes_weed > votes_crop:
                final_label = "weed"
                decision_rule = "majority_vote" if votes_crop > 0 else "unanimous"
            else:
                is_ambiguous = True
                decision_rule = "tie_needs_manual_review"

        # Pick representative: prefer members matching final_label, highest border_score, smallest numeric_id
        if final_label:
            matching = [idx for idx in member_idxs if records[idx]["raw_label"] == final_label]
            pool = matching if matching else member_idxs
        else:
            pool = member_idxs

        rep_idx = max(
            pool,
            key=lambda idx: (round(float(border_scores[idx]), 4), -numeric_id(records[idx]["filename"])),
        )

        entry = {
            "group_id": gid,
            "size": len(member_idxs),
            "members": fnames,
            "member_raw_labels": {m["filename"]: m["raw_label"] for m in members},
            "votes_crop": votes_crop,
            "votes_weed": votes_weed,
            "corrections_applied": [f"{fn}->{lbl}" for fn, lbl, _ in applied_corrs],
            "overrides_applied": [f"{fn}->{lbl}" for fn, lbl, _ in applied_overrides],
            "has_mixed_txt": any(m["is_mixed_txt"] for m in members),
            "final_label": final_label,
            "decision_rule": decision_rule,
            "is_ambiguous": is_ambiguous,
            "representative": records[rep_idx]["filename"],
            "rep_border_score": round(float(border_scores[rep_idx]), 3),
        }
        group_entries.append(entry)
        if is_ambiguous:
            ambiguous.append(entry)

    return group_entries, ambiguous


def save_review_sheet(
    records: list[dict],
    group_entries: list[dict],
    scored_pairs: list[tuple[int, int, float, float]],
    hist_thresh: float,
    sim_thresh: float,
    out_path: Path,
) -> None:
    """Create a visual review contact sheet for suspicious/ambiguous groups and borderline pairs."""
    fname_to_path = {r["filename"]: r["path"] for r in records}

    # Collect rows to show: (title, list_of_filenames)
    rows_to_plot: list[tuple[str, list[str]]] = []

    # 1) Ambiguous groups (ties/conflicts)
    for g in group_entries:
        if g["is_ambiguous"]:
            rows_to_plot.append(
                (f"AMBIGUOUS G{g['group_id']} ({g['decision_rule']}) c={g['votes_crop']}/w={g['votes_weed']}", g["members"][:6])
            )

    # 2) Suspiciously large (>=8) or singleton (==1) groups (up to 6 each)
    large_groups = [g for g in group_entries if g["size"] >= 8]
    for g in large_groups[:6]:
        rows_to_plot.append(
            (f"LARGE G{g['group_id']} (n={g['size']}, {g['final_label']})", g["members"][:6])
        )

    singletons = [g for g in group_entries if g["size"] == 1]
    if singletons:
        rows_to_plot.append(
            (f"SINGLETONS (showing up to 6 of {len(singletons)})", [g["members"][0] for g in singletons[:6]])
        )

    # 3) Borderline rejected pairs (close to threshold)
    borderline = [
        (i, j, hd, sim)
        for i, j, hd, sim in scored_pairs
        if not (hd <= hist_thresh and sim >= sim_thresh)
        and hd <= hist_thresh * 1.4
        and sim >= sim_thresh - 0.15
    ]
    borderline.sort(key=lambda x: -x[3])
    for i, j, hd, sim in borderline[:4]:
        rows_to_plot.append(
            (f"BORDERLINE REJECTED hd={hd:.3f} sim={sim:.3f}", [records[i]["filename"], records[j]["filename"]])
        )

    # 4) Weakest accepted edges
    accepted = [(i, j, hd, sim) for i, j, hd, sim in scored_pairs if hd <= hist_thresh and sim >= sim_thresh]
    accepted.sort(key=lambda x: x[3])
    for i, j, hd, sim in accepted[:4]:
        rows_to_plot.append(
            (f"WEAKEST ACCEPTED hd={hd:.3f} sim={sim:.3f}", [records[i]["filename"], records[j]["filename"]])
        )

    if not rows_to_plot:
        rows_to_plot.append(("Sample groups (no anomalies)", [g["representative"] for g in group_entries[:6]]))

    n_rows = len(rows_to_plot)
    n_cols = max(len(fnames) for _, fnames in rows_to_plot)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.8 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for r_idx, (row_title, fnames) in enumerate(rows_to_plot):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            if c_idx < len(fnames):
                fn = fnames[c_idx]
                img = cv.imread(fname_to_path[fn])
                if img is not None:
                    img_rgb = cv.cvtColor(cv.resize(img, (160, 160)), cv.COLOR_BGR2RGB)
                    ax.imshow(img_rgb)
                title = f"{row_title}\n{fn}" if c_idx == 0 else fn
                ax.set_title(title, fontsize=7)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved visual review sheet: {out_path}")


def print_diagnostics(
    records: list[dict],
    hist_dists: np.ndarray,
    patches_32: list[np.ndarray],
    templates_d4: list[list[np.ndarray]],
    scored_pairs: list[tuple[int, int, float, float]],
    group_entries: list[dict],
    hist_thresh: float,
    sim_thresh: float,
) -> None:
    fname_to_idx = {r["filename"]: i for i, r in enumerate(records)}
    fname_to_gid = {}
    for g in group_entries:
        for fn in g["members"]:
            fname_to_gid[fn] = g["group_id"]

    print("\n=== ANCHOR PAIR DIAGNOSTICS ===")
    for a, b in ANCHOR_PAIRS:
        ia, ib = fname_to_idx[a], fname_to_idx[b]
        hd = float(hist_dists[ia, ib])
        sim = max(
            compute_d4_shift_sim(patches_32[ia], templates_d4[ib]),
            compute_d4_shift_sim(patches_32[ib], templates_d4[ia]),
        )
        same = fname_to_gid[a] == fname_to_gid[b]
        print(f"  {a} <-> {b}: hist_dist={hd:.4f}, d4_shift_sim={sim:.4f}, same_group={same} (G{fname_to_gid[a]}/G{fname_to_gid[b]})")

    print("\n=== SPECIAL AUDIT GROUPS (106, 1835, 1168, 1852, 3820) ===")
    for target in ("agri_0_106.jpeg", "agri_0_1835.jpeg", "agri_0_1168.jpeg", "agri_0_1852.jpeg", "agri_0_3820.jpeg"):
        gid = fname_to_gid[target]
        g = group_entries[gid - 1]
        print(
            f"  {target} -> G{gid} (size={g['size']}, votes=c:{g['votes_crop']}/w:{g['votes_weed']}, "
            f"corr={g['corrections_applied']}, final={g['final_label']}, rule={g['decision_rule']}, rep={g['representative']})"
        )

    print("\n=== SIMILARITY DISTRIBUTION (candidate pairs) ===")
    sims = np.array([s for _, _, _, s in scored_pairs], dtype=np.float32)
    hds = np.array([h for _, _, h, _ in scored_pairs], dtype=np.float32)
    bins = [(0.9, 1.01), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7), (0.5, 0.6), (0.4, 0.5), (0.3, 0.4), (-1.0, 0.3)]
    for lo, hi in bins:
        cnt = int(np.sum((sims >= lo) & (sims < hi) & (hds <= hist_thresh)))
        print(f"  d4_shift_sim in [{lo:5.2f}, {hi:5.2f}) & hist_dist<={hist_thresh:.2f}: {cnt:5d} pairs")

    size_hist = Counter(g["size"] for g in group_entries)
    rule_hist = Counter(g["decision_rule"] for g in group_entries)
    label_hist = Counter(g["final_label"] or "UNRESOLVED" for g in group_entries)
    print("\n=== GROUP SUMMARY ===")
    print(f"  Total groups       : {len(group_entries)}")
    print(f"  Group size dist    : {dict(sorted(size_hist.items()))}")
    print(f"  Decision rules     : {dict(sorted(rule_hist.items()))}")
    print(f"  Final class counts : {dict(sorted(label_hist.items()))}")

    # Check if any singleton has a suspiciously close neighbor
    singletons = [g for g in group_entries if g["size"] == 1]
    if singletons:
        print(f"\n=== SINGLETON NEAREST NEIGHBORS (showing up to 15 of {len(singletons)}) ===")
        for g in singletons[:15]:
            idx = fname_to_idx[g["members"][0]]
            row = hist_dists[idx].copy()
            row[idx] = 999.0
            nn_idx = int(np.argmin(row))
            nn_hd = float(row[nn_idx])
            nn_sim = max(
                compute_d4_shift_sim(patches_32[idx], templates_d4[nn_idx]),
                compute_d4_shift_sim(patches_32[nn_idx], templates_d4[idx]),
            )
            print(
                f"  {g['members'][0]} ({records[idx]['raw_label']}) -> nearest {records[nn_idx]['filename']} "
                f"({records[nn_idx]['raw_label']}): hist_dist={nn_hd:.4f}, d4_shift_sim={nn_sim:.4f}"
            )


def build_dataset_clean(
    records: list[dict],
    group_entries: list[dict],
    output_dir: Path,
    manifest_path: Path,
    overwrite: bool,
    seed: int = 42,
) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Pass --overwrite to rebuild it."
            )
        shutil.rmtree(output_dir)

    fname_to_path = {r["filename"]: Path(r["path"]) for r in records}
    reps = [g["representative"] for g in group_entries]
    labels = [g["final_label"] for g in group_entries]
    gids = [g["group_id"] for g in group_entries]

    train_idx, test_idx = train_test_split(
        np.arange(len(group_entries)),
        test_size=0.20,
        stratify=labels,
        random_state=seed,
    )
    split_by_pos = {}
    for i in train_idx:
        split_by_pos[int(i)] = "train"
    for i in test_idx:
        split_by_pos[int(i)] = "test"

    for split in ("train", "test"):
        for cls in ("crop", "weed"):
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    manifest_rows = []
    for pos, g in enumerate(group_entries):
        split = split_by_pos[pos]
        cls = g["final_label"]
        rep = g["representative"]
        src = fname_to_path[rep]
        dst = output_dir / split / cls / rep
        shutil.copy2(src, dst)
        counts[(split, cls)] += 1
        g["split"] = split
        manifest_rows.append(
            {
                "group_id": g["group_id"],
                "size": g["size"],
                "members": ";".join(g["members"]),
                "votes_crop": g["votes_crop"],
                "votes_weed": g["votes_weed"],
                "corrections_applied": ";".join(g["corrections_applied"]),
                "overrides_applied": ";".join(g["overrides_applied"]),
                "has_mixed_txt": g["has_mixed_txt"],
                "final_label": cls,
                "decision_rule": g["decision_rule"],
                "representative": rep,
                "rep_border_score": g["rep_border_score"],
                "split": split,
            }
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n=== dataset_clean CREATED ===")
    print(f"  Output dir : {output_dir}")
    print(f"  train/crop : {counts[('train', 'crop')]}")
    print(f"  train/weed : {counts[('train', 'weed')]}")
    print(f"  test/crop  : {counts[('test', 'crop')]}")
    print(f"  test/weed  : {counts[('test', 'weed')]}")
    print(f"  TOTAL      : {sum(counts.values())} (train={len(train_idx)}, test={len(test_idx)})")
    print(f"  Manifest   : {manifest_path}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Deduplicate and clean agri_data into dataset_clean.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=repo_root / "archive" / "agri_data" / "data",
    )
    parser.add_argument(
        "--dataset-final-dir",
        type=Path,
        default=repo_root / "archive" / "agri_data" / "dataset_final",
    )
    parser.add_argument(
        "--corrections",
        type=Path,
        default=repo_root / "tools" / "label_corrections.csv",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=repo_root / "tools" / "manual_overrides.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "archive" / "agri_data" / "dataset_clean",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=repo_root / "reports",
    )
    parser.add_argument("--hist-prefilter", type=float, default=0.45)
    parser.add_argument("--hist-thresh", type=float, default=0.35)
    parser.add_argument("--sim-thresh", type=float, default=0.60)
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    records = load_raw_records(args.data_dir, args.dataset_final_dir)
    corrections = load_corrections(args.corrections)
    overrides = load_overrides(args.overrides)

    # Verify all 34 correction files exist in raw data
    all_fnames = {r["filename"] for r in records}
    missing_corr = sorted(set(corrections.keys()) - all_fnames)
    if missing_corr:
        raise ValueError(f"Correction files missing from raw data: {missing_corr}")

    hists, patches_32, templates_d4, border_scores = compute_signatures(records)
    hist_dists, scored_pairs = compute_pairwise_candidates(
        hists, patches_32, templates_d4, hist_prefilter=args.hist_prefilter
    )
    groups, _ = build_groups(records, scored_pairs, hist_thresh=args.hist_thresh, sim_thresh=args.sim_thresh)
    group_entries, ambiguous = decide_group_labels(records, groups, border_scores, corrections, overrides)

    print_diagnostics(
        records,
        hist_dists,
        patches_32,
        templates_d4,
        scored_pairs,
        group_entries,
        args.hist_thresh,
        args.sim_thresh,
    )

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    groups_json = args.reports_dir / "dedup_groups.json"
    groups_json.write_text(json.dumps(group_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved group metadata: {groups_json}")

    save_review_sheet(
        records,
        group_entries,
        scored_pairs,
        args.hist_thresh,
        args.sim_thresh,
        args.reports_dir / "dedup_review.png",
    )

    if ambiguous:
        print(f"\n[ACTION REQUIRED] {len(ambiguous)} ambiguous group(s) require manual decision:")
        for g in ambiguous:
            print(
                f"  G{g['group_id']}: rule={g['decision_rule']}, votes=c:{g['votes_crop']}/w:{g['votes_weed']}, "
                f"corr={g['corrections_applied']}, members={g['members']}"
            )

    if args.analyze_only:
        print("\n[INFO] --analyze-only mode complete; dataset_clean was not written.")
        return

    if ambiguous:
        print("\n[STOP] Refusing to build dataset_clean while ambiguous groups remain unresolved.", file=sys.stderr)
        sys.exit(2)

    build_dataset_clean(
        records,
        group_entries,
        output_dir=args.output_dir,
        manifest_path=args.reports_dir / "dataset_clean_manifest.csv",
        overwrite=args.overwrite,
        seed=42,
    )


if __name__ == "__main__":
    main()
