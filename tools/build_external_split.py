#!/usr/bin/env python3
"""
Stage 1: Build Deterministic, Session-Grouped Train/Test Split Manifest
for CropAndWeed (Sugar beet clean 0-unmapped subset from extracted images).

Enforces:
  - Zero session overlap between train and test (grouped by 4-digit recording session)
  - Stratified balance across application/experimental sets, mixed frames, and crop/weed boxes
  - Cross-split visual similarity audit (64x64 grayscale cosine similarity)
  - Strict read-only access to _candidate_datasets/
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np


WORKSPACE_ROOT = Path(r"C:\Uygulamalar\Code\FloraScan-Workspace")
CNW_ROOT = WORKSPACE_ROOT / "_candidate_datasets" / "CropAndWeed_stage0"
OUT_DIR = WORKSPACE_ROOT / "crop-weed-classif" / "reports" / "external_multi_roi"

SUGAR_BEET_IDS = {7, 8, 9, 10, 11, 12}
WEED_IDS = {
    31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86, 32, 29, 33, 37, 49, 30, 44, 66,
    87, 89, 91, 61, 79, 34, 41, 52, 35, 36, 78, 38, 39, 71, 72, 88, 42, 45, 70,
    47, 51, 54, 58, 60, 80, 83, 96, 22, 63, 85, 56, 57, 64, 77, 50, 59, 67, 76,
}

SEED = 42
TEST_FRACTION = 0.20


def load_extracted_sugar_beet() -> list[dict]:
    img_dir = CNW_ROOT / "images"
    bb_dir = CNW_ROOT / "bboxes"
    param_dir = CNW_ROOT / "params"

    records: list[dict] = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        stem = img_path.stem
        bf = bb_dir / f"{stem}.csv"
        if not bf.exists():
            continue
        raw = bf.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        rows = [r for r in csv.reader(raw.splitlines()) if len(r) >= 5]
        lids = [int(float(r[4])) for r in rows]
        # Clean Sugar beet subset: >=1 Sugar beet and ZERO unmapped/other-crop/255 boxes
        if not any(l in SUGAR_BEET_IDS for l in lids):
            continue
        if not all((l in SUGAR_BEET_IDS or l in WEED_IDS) for l in lids):
            continue

        parts = stem.split("-")
        rec_set = parts[0]
        session = f"{parts[0]}-{parts[1]}"

        sep = -1
        pf = param_dir / f"{stem}.csv"
        if pf.exists():
            plines = pf.read_text(encoding="utf-8").strip().splitlines()
            if len(plines) >= 2:
                vals = [int(x.strip()) for x in plines[1].split(",")]
                if len(vals) >= 4:
                    sep = vals[3]

        boxes = []
        n_crop = 0
        n_weed = 0
        for r in rows:
            lid = int(float(r[4]))
            cls = "crop" if lid in SUGAR_BEET_IDS else "weed"
            if cls == "crop":
                n_crop += 1
            else:
                n_weed += 1
            boxes.append({
                "x1": float(r[0]),
                "y1": float(r[1]),
                "x2": float(r[2]),
                "y2": float(r[3]),
                "cls": cls,
                "label_id": lid,
            })

        records.append({
            "stem": stem,
            "image_path": str(img_path),
            "rec_set": rec_set,
            "session": session,
            "separability": sep,
            "n_boxes": len(boxes),
            "n_crop": n_crop,
            "n_weed": n_weed,
            "is_mixed": bool(n_crop > 0 and n_weed > 0),
            "boxes": boxes,
        })
    return records


def assign_session_split(records: list[dict], test_frac: float = TEST_FRACTION, seed: int = SEED) -> tuple[set[str], set[str]]:
    by_sess: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_sess[r["session"]].append(r)

    total_imgs = len(records)
    total_mixed = sum(1 for r in records if r["is_mixed"])
    total_weeds = sum(r["n_weed"] for r in records)
    total_crops = sum(r["n_crop"] for r in records)

    target_imgs = total_imgs * test_frac
    target_mixed = total_mixed * test_frac
    target_weeds = total_weeds * test_frac
    target_crops = total_crops * test_frac

    sessions = sorted(by_sess.keys())
    sess_stats = {
        s: (
            len(by_sess[s]),
            sum(1 for r in by_sess[s] if r["is_mixed"]),
            sum(r["n_weed"] for r in by_sess[s]),
            sum(r["n_crop"] for r in by_sess[s]),
        )
        for s in sessions
    }

    # Monte Carlo search over deterministic random session subsets to match target proportions closely
    rng = np.random.default_rng(seed)
    n_sess = len(sessions)
    n_test_sess = max(2, int(round(n_sess * test_frac)))

    best_score = float("inf")
    best_test: set[str] = set()
    for _ in range(25000):
        pick = rng.choice(n_sess, size=n_test_sess, replace=False)
        ti = tm = tw = tc = 0
        for idx in pick:
            si, sm, sw, sc = sess_stats[sessions[idx]]
            ti += si
            tm += sm
            tw += sw
            tc += sc
        score = (
            abs(ti - target_imgs) / max(1.0, target_imgs)
            + 1.2 * abs(tm - target_mixed) / max(1.0, target_mixed)
            + 1.5 * abs(tw - target_weeds) / max(1.0, target_weeds)
            + abs(tc - target_crops) / max(1.0, target_crops)
        )
        if score < best_score:
            best_score = score
            best_test = {sessions[idx] for idx in pick}

    train_sess = set(sessions) - best_test
    assert train_sess.isdisjoint(best_test), "Session overlap detected!"
    return train_sess, best_test


def compute_cross_split_max_sim(train_recs: list[dict], test_recs: list[dict]) -> dict:
    def load_vecs(recs: list[dict]) -> np.ndarray:
        vecs = []
        for r in recs:
            im = cv.imread(r["image_path"], cv.IMREAD_GRAYSCALE)
            v = cv.resize(im, (64, 64), interpolation=cv.INTER_AREA).astype(np.float32).ravel()
            v -= v.mean()
            norm = float(np.linalg.norm(v))
            if norm > 1e-6:
                v /= norm
            vecs.append(v)
        return np.vstack(vecs)

    v_tr = load_vecs(train_recs)
    v_te = load_vecs(test_recs)
    sim = v_te @ v_tr.T
    max_per_test = sim.max(axis=1)
    return {
        "max_sim": round(float(max_per_test.max()), 4),
        "p95_sim": round(float(np.percentile(max_per_test, 95)), 4),
        "median_sim": round(float(np.median(max_per_test)), 4),
        "n_test_gt_085": int(np.sum(max_per_test > 0.85)),
    }


def summarize_split(recs: list[dict]) -> dict:
    return {
        "n_images": len(recs),
        "n_sessions": len({r["session"] for r in recs}),
        "n_ave": sum(1 for r in recs if r["rec_set"] == "ave"),
        "n_vwg": sum(1 for r in recs if r["rec_set"] == "vwg"),
        "n_mixed_frames": sum(1 for r in recs if r["is_mixed"]),
        "n_boxes": sum(r["n_boxes"] for r in recs),
        "n_crop_boxes": sum(r["n_crop"] for r in recs),
        "n_weed_boxes": sum(r["n_weed"] for r in recs),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_extracted_sugar_beet()
    assert len(records) > 0, "No extracted Sugar beet images found!"

    train_sess, test_sess = assign_session_split(records, TEST_FRACTION, args.seed)
    for r in records:
        r["split"] = "test" if r["session"] in test_sess else "train"

    train_recs = [r for r in records if r["split"] == "train"]
    test_recs = [r for r in records if r["split"] == "test"]

    assert {r["session"] for r in train_recs}.isdisjoint({r["session"] for r in test_recs})
    assert {r["stem"] for r in train_recs}.isdisjoint({r["stem"] for r in test_recs})

    sim_audit = compute_cross_split_max_sim(train_recs, test_recs)

    manifest = {
        "dataset": "CropAndWeed_SugarBeet_Clean_2of4_4of4",
        "seed": args.seed,
        "group_key": "session (4-digit recording session)",
        "summary": {
            "total": summarize_split(records),
            "train": summarize_split(train_recs),
            "test": summarize_split(test_recs),
        },
        "leakage_audit": {
            "session_overlap": 0,
            "stem_overlap": 0,
            "cross_split_cosine_sim": sim_audit,
        },
        "records": records,
    }

    out_path = OUT_DIR / "split_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Stage 1] Locked session-grouped split manifest:")
    print("  Train:", manifest["summary"]["train"])
    print("  Test: ", manifest["summary"]["test"])
    print("  Leakage audit:", manifest["leakage_audit"])
    print(f"  Saved -> {out_path}")


if __name__ == "__main__":
    main()
