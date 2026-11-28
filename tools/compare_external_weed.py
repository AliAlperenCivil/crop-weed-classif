#!/usr/bin/env python3
"""
Phase 1 (Read-Only): External Weed Generalization Comparison on CottonWeedID15.

Samples deterministically & group-aware (at most 1 file per 32-hex UUID crop group) across
all 15 weed species in CottonWeedID15, applies center-square crop -> 512x512 (INTER_AREA),
and evaluates V0, V1, V2 (plus V1+aug, V2+aug) models trained ONLY on dataset_clean/train.

CottonWeedID15 is strictly held-out evaluation only (never used for training or tuning).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.svm import SVC

from ab_masked_features import (
    load_or_extract_aug_features,
    load_or_extract_clean_features,
)
from feature_variants import EXTRACTORS
from robustness_common import CLASS_NAMES, FEATURE_NAMES, load_split


UUID_RE = re.compile(r"^([0-9a-f]{32})__", re.IGNORECASE)
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def center_square_512(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    sq = img_bgr[y0 : y0 + s, x0 : x0 + s]
    return cv.resize(sq, (512, 512), interpolation=cv.INTER_AREA)


def select_cottonweed_sample(root: Path, per_species: int, seed: int) -> list[dict]:
    """Deterministic group-aware sampling: at most 1 image per UUID multi-crop group."""
    if not root.is_dir():
        raise FileNotFoundError(f"CottonWeedID15 folder not found: {root}")

    rng = random.Random(seed)
    selection: list[dict] = []
    seen_uuids: set[str] = set()

    for species in sorted(os.listdir(root)):
        sp_dir = root / species
        if not sp_dir.is_dir():
            continue
        files = sorted([f for f in os.listdir(sp_dir) if f.lower().endswith(IMAGE_EXTS)])
        groups: dict[str, list[str]] = defaultdict(list)
        for fn in files:
            m = UUID_RE.match(fn)
            gkey = f"uuid:{m.group(1).lower()}" if m else f"single:{fn}"
            groups[gkey].append(fn)

        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        chosen_keys: list[str] = []
        for gk in group_keys:
            if gk.startswith("uuid:") and gk in seen_uuids:
                continue
            chosen_keys.append(gk)
            if gk.startswith("uuid:"):
                seen_uuids.add(gk)
            if len(chosen_keys) >= per_species:
                break

        for gk in sorted(chosen_keys):
            chosen_fn = sorted(groups[gk])[0]
            selection.append(
                {
                    "species": species,
                    "group_key": gk,
                    "filename": chosen_fn,
                    "rel_path": f"{species}/{chosen_fn}",
                    "abs_path": str(sp_dir / chosen_fn),
                }
            )
    return selection


def load_or_extract_external_features(
    selection: list[dict],
    cache_file: Path,
) -> dict[str, np.ndarray]:
    sel_keys = [s["rel_path"] for s in selection]
    if cache_file.is_file():
        data = dict(np.load(cache_file, allow_pickle=False))
        if list(data["rel_paths"].tolist()) == sel_keys:
            print(f"[INFO] Loaded cached external CottonWeedID15 features ({len(sel_keys)} imgs) from {cache_file}")
            return data

    print(f"[INFO] Reading & extracting V0/V1/V2 features for {len(selection)} CottonWeedID15 images...")
    out: dict[str, np.ndarray] = {
        "V0": np.zeros((len(selection), 9), dtype=np.float64),
        "V1": np.zeros((len(selection), 9), dtype=np.float64),
        "V2": np.zeros((len(selection), 9), dtype=np.float64),
        "rel_paths": np.array(sel_keys),
    }
    for i, item in enumerate(selection):
        im = cv.imread(item["abs_path"])
        if im is None:
            raise RuntimeError(f"Unreadable external image: {item['abs_path']}")
        sq512 = center_square_512(im)
        for vname, fn in EXTRACTORS.items():
            out[vname][i] = fn(sq512)
        if (i + 1) % 60 == 0 or (i + 1) == len(selection):
            print(f"  Processed {i + 1}/{len(selection)} external images...", flush=True)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, **out)
    print(f"[INFO] Saved external feature cache to {cache_file}")
    return out


def eval_external_predictions(
    X_ext: np.ndarray,
    clf: object,
    threshold: float,
    min_green: float,
) -> dict:
    """Apply exact Raspberry Pi decision gates (empty -> unknown -> crop/weed) on all-weed set."""
    gr = X_ext[:, 3]
    n = len(X_ext)
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_ext)
        raw_pred = np.argmax(proba, axis=1)
        conf = np.max(proba, axis=1)
        final_pred = []
        for i in range(n):
            if gr[i] < min_green:
                final_pred.append("empty")
            elif conf[i] < threshold:
                final_pred.append("unknown")
            else:
                final_pred.append(CLASS_NAMES[int(raw_pred[i])])
        final_arr = np.array(final_pred)
        return {
            "n_total": n,
            "raw_weed_count": int(np.sum(raw_pred == 1)),
            "raw_weed_recall": float(np.mean(raw_pred == 1)),
            "confident_weed_count": int(np.sum(final_arr == "weed")),
            "confident_weed_rate": float(np.mean(final_arr == "weed")),
            "unknown_count": int(np.sum(final_arr == "unknown")),
            "unknown_rate": float(np.mean(final_arr == "unknown")),
            "empty_count": int(np.sum(final_arr == "empty")),
            "empty_rate": float(np.mean(final_arr == "empty")),
            "false_crop_count": int(np.sum(final_arr == "crop")),
            "false_crop_rate": float(np.mean(final_arr == "crop")),
            "raw_pred": raw_pred,
        }
    raw_pred = clf.predict(X_ext)
    return {
        "n_total": n,
        "raw_weed_count": int(np.sum(raw_pred == 1)),
        "raw_weed_recall": float(np.mean(raw_pred == 1)),
        "confident_weed_count": None,
        "confident_weed_rate": None,
        "unknown_count": None,
        "unknown_rate": None,
        "empty_count": int(np.sum(gr < min_green)),
        "empty_rate": float(np.mean(gr < min_green)),
        "false_crop_count": None,
        "false_crop_rate": None,
        "raw_pred": raw_pred,
    }


def mcnemar_exact(pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact two-sided McNemar test comparing two binary predictions on all-weed ground truth (y=1)."""
    a_ok = pred_a == 1
    b_ok = pred_b == 1
    b = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    c = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    n_disc = b + c
    pval = float(binomtest(b, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "n_discordant": n_disc, "p_value": pval}


def make_classifiers(seed: int) -> dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale"),
    }


def render_markdown(payload: dict) -> str:
    n_ext = payload["n_external"]
    lines = [
        "# FloraScan — External Weed Generalization Benchmark (`CottonWeedID15`)",
        "",
        f"- **External set (read-only, zero training/tuning):** `{n_ext}` images (`{payload['per_species']}` per species × 15 species, group-aware UUID deduplicated, `seed={payload['seed']}`, center-square → `512×512`)",
        f"- **Decision gates:** Pi logic (`min_green={payload['min_green']}` → `empty`, `threshold={payload['threshold']}` → `unknown`)",
        "- **False-positive guard:** Every variant's `dataset_clean/test` (`41 crop`) Crop Recall is reported alongside external Weed Recall.",
        "",
        "## 1. Overall External Performance — Random Forest Variants (+ FP Guard)",
        "",
        "| Variant | Raw Weed Recall (k/N) | Confident Weed Rate | Unknown @0.65 | Empty (<0.03) | False Crop Rate | `dataset_clean/test` Crop Recall (FP Guard) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("V0", "V1", "V2", "V1+aug", "V2+aug"):
        r = payload["rf_overall"][key]
        cr = payload["clean_crop_recall"][key]
        lines.append(
            f"| **{key}** | **{r['raw_weed_recall']*100:.2f}%** ({r['raw_weed_count']}/{n_ext}) | "
            f"{r['confident_weed_rate']*100:.2f}% ({r['confident_weed_count']}) | "
            f"{r['unknown_rate']*100:.1f}% ({r['unknown_count']}) | "
            f"{r['empty_rate']*100:.1f}% ({r['empty_count']}) | "
            f"{r['false_crop_rate']*100:.1f}% ({r['false_crop_count']}) | "
            f"**{cr*100:.2f}%** |"
        )

    lines.extend([
        "",
        "## 2. All 4 Classifiers on CottonWeedID15 (Raw Weed Recall / `dataset_clean/test` Crop Recall)",
        "",
        "| Variant | Random Forest | Gradient Boosting | Logistic Regression | SVM (RBF) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for vname in ("V0", "V1", "V2"):
        cells = []
        for mn in ("Random Forest", "Gradient Boosting", "Logistic Regression", "SVM (RBF)"):
            m = payload["all_models"][vname][mn]
            cells.append(f"{m['raw_weed_recall']*100:.1f}% / {m['clean_crop_recall']*100:.1f}%")
        lines.append(f"| **{vname}** | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Exact McNemar Paired Tests (RF Raw Weed Recall)",
        "",
        "| Comparison (A vs B) | A only right | B only right | Discordant | Exact p-value |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for pair_name, mc in payload["mcnemar"].items():
        lines.append(
            f"| `{pair_name}` | {mc['a_only_correct']} | {mc['b_only_correct']} | "
            f"{mc['n_discordant']} | **`{mc['p_value']:.4f}`** |"
        )

    lines.extend([
        "",
        "## 4. Performance by `green_ratio` Band (RF Raw Weed Recall)",
        "",
        "| `green_ratio` Band | n | V0 | V1 | V2 | V1+aug | V2+aug |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for band in ("<10%", "10-45% (working window)", ">45%"):
        b = payload["green_ratio_bands"][band]
        lines.append(
            f"| {band} | {b['n']} | "
            + " | ".join(f"{b['recalls'][k]*100:.1f}%" if b["n"] > 0 else "—" for k in ("V0", "V1", "V2", "V1+aug", "V2+aug"))
            + " |"
        )

    lines.extend([
        "",
        "## 5. Per-Species Raw Weed Recall (15 Species, RF)",
        "",
        "| Species | n | V0 | V1 | V2 | V1+aug | V2+aug |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sp, row in payload["per_species_recall"].items():
        lines.append(
            f"| {sp} | {row['n']} | "
            + " | ".join(f"{row['recalls'][k]*100:.1f}%" for k in ("V0", "V1", "V2", "V1+aug", "V2+aug"))
            + " |"
        )

    lines.extend([
        "",
        "## 6. Feature Distribution Shift Diagnostics (Medians: CottonWeedID15 vs `dataset_clean`)",
        "",
        "| Feature | V0 `clean crop` | V0 `clean weed` | V0 `CottonWeed` | V2 `clean crop` | V2 `clean weed` | V2 `CottonWeed` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    sh = payload["feature_shift_medians"]
    for i, fn in enumerate(FEATURE_NAMES):
        lines.append(
            f"| `{fn}` | {sh['V0']['clean_crop'][i]:.2f} | {sh['V0']['clean_weed'][i]:.2f} | {sh['V0']['external'][i]:.2f} | "
            f"{sh['V2']['clean_crop'][i]:.2f} | {sh['V2']['clean_weed'][i]:.2f} | {sh['V2']['external'][i]:.2f} |"
        )

    if payload.get("phase2_gate_full"):
        lines.extend([
            "",
            "## 7. Combined Phase 2 Production Gate Verdict (K1 + K2 + K3 + K4 — Read-Only)",
            "",
            "| Variant | K1 (Soil Independence) | K2 (Internal CV F1 & ConfAcc) | K3 (Crop Recall FP Guard) | K4 (External Weed ≥ V0) | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for vname in ("V1", "V2"):
            g = payload["phase2_gate_full"][vname]
            lines.append(
                f"| **{vname}** | {'✅' if g['K1'] else '❌'} | {'✅' if g['K2'] else '❌'} | "
                f"{'✅' if g['K3'] else '❌'} | {'✅' if g['K4'] else '❌'} ({g['K4_detail']}) | "
                f"**{'PASS' if g['ALL_PASS'] else 'FAIL'}** |"
            )
        lines.append(f"\n**Phase 2 Automatic Recommendation:** `{payload['phase2_recommendation']}` *(diagnostic only; awaiting user approval)*.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate V0/V1/V2 models on held-out CottonWeedID15.")
    parser.add_argument("--dataset", type=Path, default=repo_root / "archive" / "agri_data" / "dataset_clean")
    parser.add_argument("--external-dir", type=Path, default=repo_root / "archive" / "external_test" / "CottonWeedID15")
    parser.add_argument("--cache-dir", type=Path, default=repo_root / "archive" / "feature_cache")
    parser.add_argument("--reports-dir", type=Path, default=repo_root / "reports")
    parser.add_argument("--per-species", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--min-green", type=float, default=0.03)
    args = parser.parse_args()

    train_paths, y_train = load_split(args.dataset, "train")
    test_paths, y_test = load_split(args.dataset, "test")
    all_paths = train_paths + test_paths

    clean_feats = load_or_extract_clean_features(train_paths, test_paths, args.cache_dir / "dataset_clean_v012.npz")
    aug_feats = load_or_extract_aug_features(all_paths, args.cache_dir / "dataset_clean_aug_v12.npz")

    selection = select_cottonweed_sample(args.external_dir, per_species=args.per_species, seed=args.seed)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    sel_csv = args.reports_dir / "external_cottonweed_selection.csv"
    with sel_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["species", "group_key", "filename", "rel_path"])
        writer.writeheader()
        for row in selection:
            writer.writerow({k: row[k] for k in ["species", "group_key", "filename", "rel_path"]})
    print(f"[INFO] Selected {len(selection)} external CottonWeedID15 images -> {sel_csv}")

    ext_feats = load_or_extract_external_features(
        selection,
        args.cache_dir / f"cottonweed_p{args.per_species}_s{args.seed}.npz",
    )

    rf_overall: dict[str, dict] = {}
    rf_raw_preds: dict[str, np.ndarray] = {}
    clean_crop_recall: dict[str, float] = {}
    all_models: dict[str, dict] = {}

    for vname in ("V0", "V1", "V2"):
        all_models[vname] = {}
        X_tr, X_te = clean_feats[f"{vname}_train"], clean_feats[f"{vname}_test"]
        X_ext = ext_feats[vname]
        for mn, clf in make_classifiers(args.seed).items():
            clf.fit(X_tr, y_train)
            te_pred = clf.predict(X_te)
            cr = float(recall_score(y_test, te_pred, pos_label=0, zero_division=0))
            ev = eval_external_predictions(X_ext, clf, args.threshold, args.min_green)
            raw_p = ev.pop("raw_pred")
            all_models[vname][mn] = {"raw_weed_recall": ev["raw_weed_recall"], "clean_crop_recall": cr}
            if mn == "Random Forest":
                rf_overall[vname] = ev
                rf_raw_preds[vname] = raw_p
                clean_crop_recall[vname] = cr

    # Train-only photometric augmented RF for V1+aug and V2+aug (indices 0..len(train_paths)-1 ONLY)
    n_tr = len(train_paths)
    for vname in ("V1", "V2"):
        key = f"{vname}+aug"
        X_tr_base = clean_feats[f"{vname}_train"]
        X_tr_aug = aug_feats[f"{vname}_aug"][:n_tr].reshape(-1, 9)
        X_tr_comb = np.vstack([X_tr_base, X_tr_aug])
        y_tr_comb = np.concatenate([y_train, np.repeat(y_train, aug_feats[f"{vname}_aug"].shape[1])])
        clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=args.seed, n_jobs=1)
        clf.fit(X_tr_comb, y_tr_comb)
        te_pred = clf.predict(clean_feats[f"{vname}_test"])
        clean_crop_recall[key] = float(recall_score(y_test, te_pred, pos_label=0, zero_division=0))
        ev = eval_external_predictions(ext_feats[vname], clf, args.threshold, args.min_green)
        rf_raw_preds[key] = ev.pop("raw_pred")
        rf_overall[key] = ev

    for key in ("V0", "V1", "V2", "V1+aug", "V2+aug"):
        r = rf_overall[key]
        print(
            f"  [EXT {key:6s}] raw_weed={r['raw_weed_recall']*100:5.2f}% ({r['raw_weed_count']}/{len(selection)}), "
            f"conf_weed={r['confident_weed_rate']*100:5.2f}%, unk={r['unknown_rate']*100:4.1f}%, "
            f"empty={r['empty_rate']*100:4.1f}%, false_crop={r['false_crop_rate']*100:4.1f}% | "
            f"clean_crop_rec={clean_crop_recall[key]*100:5.1f}%"
        )

    mcnemar = {
        "V2 vs V0": mcnemar_exact(rf_raw_preds["V2"], rf_raw_preds["V0"]),
        "V1 vs V0": mcnemar_exact(rf_raw_preds["V1"], rf_raw_preds["V0"]),
        "V2 vs V1": mcnemar_exact(rf_raw_preds["V2"], rf_raw_preds["V1"]),
        "V2+aug vs V2": mcnemar_exact(rf_raw_preds["V2+aug"], rf_raw_preds["V2"]),
    }

    # green_ratio strata (identical across V0/V1/V2)
    gr = ext_feats["V0"][:, 3]
    band_masks = {
        "<10%": gr < 0.10,
        "10-45% (working window)": (gr >= 0.10) & (gr <= 0.45),
        ">45%": gr > 0.45,
    }
    green_ratio_bands = {}
    for bname, bmask in band_masks.items():
        cnt = int(np.sum(bmask))
        green_ratio_bands[bname] = {
            "n": cnt,
            "recalls": {
                k: (float(np.mean(rf_raw_preds[k][bmask] == 1)) if cnt > 0 else 0.0)
                for k in ("V0", "V1", "V2", "V1+aug", "V2+aug")
            },
        }

    # Per-species recalls
    sp_arr = np.array([s["species"] for s in selection])
    per_species_recall = {}
    for sp in sorted(set(sp_arr.tolist())):
        smask = sp_arr == sp
        per_species_recall[sp] = {
            "n": int(np.sum(smask)),
            "recalls": {k: float(np.mean(rf_raw_preds[k][smask] == 1)) for k in ("V0", "V1", "V2", "V1+aug", "V2+aug")},
        }

    # Feature shift medians
    y_all = np.concatenate([y_train, y_test])
    feature_shift_medians = {}
    for vname in ("V0", "V2"):
        X_all = np.vstack([clean_feats[f"{vname}_train"], clean_feats[f"{vname}_test"]])
        feature_shift_medians[vname] = {
            "clean_crop": [float(v) for v in np.median(X_all[y_all == 0], axis=0)],
            "clean_weed": [float(v) for v in np.median(X_all[y_all == 1], axis=0)],
            "external": [float(v) for v in np.median(ext_feats[vname], axis=0)],
        }

    # Combine with masked_features_ab.json for full K1-K4 Phase 2 gate if available
    phase2_gate_full = {}
    phase2_rec = "RUN_AB_FIRST"
    ab_json = args.reports_dir / "masked_features_ab.json"
    if ab_json.is_file():
        ab = json.loads(ab_json.read_text(encoding="utf-8"))
        v0_ext_rec = rf_overall["V0"]["raw_weed_recall"]
        passers = []
        for vname in ("V1", "V2"):
            ig = ab["internal_gate"][vname]
            k4 = rf_overall[vname]["raw_weed_recall"] >= v0_ext_rec
            mc_p = mcnemar[f"{vname} vs V0"]["p_value"]
            all_pass = bool(ig["K1"] and ig["K2"] and ig["K3"] and k4)
            phase2_gate_full[vname] = {
                "K1": ig["K1"],
                "K2": ig["K2"],
                "K3": ig["K3"],
                "K4": bool(k4),
                "K4_detail": f"{rf_overall[vname]['raw_weed_recall']*100:.1f}% vs V0 {v0_ext_rec*100:.1f}%, p={mc_p:.3f}",
                "ALL_PASS": all_pass,
            }
            if all_pass:
                passers.append(vname)
        if not passers:
            phase2_rec = "KEEP_V0_REPORT_FINDINGS"
        elif len(passers) == 1:
            phase2_rec = f"PROMOTE_{passers[0]}"
        else:
            # Both pass -> pick lower within-class R2, tie -> V2
            r2_v1 = max(ab["probes"]["within_class_soil_hue_r2"]["V1"]["crop"]["r2_mean"], ab["probes"]["within_class_soil_hue_r2"]["V1"]["weed"]["r2_mean"])
            r2_v2 = max(ab["probes"]["within_class_soil_hue_r2"]["V2"]["crop"]["r2_mean"], ab["probes"]["within_class_soil_hue_r2"]["V2"]["weed"]["r2_mean"])
            phase2_rec = "PROMOTE_V2" if r2_v2 <= r2_v1 else "PROMOTE_V1"

    payload = {
        "n_external": len(selection),
        "per_species": args.per_species,
        "seed": args.seed,
        "threshold": args.threshold,
        "min_green": args.min_green,
        "rf_overall": rf_overall,
        "clean_crop_recall": clean_crop_recall,
        "all_models": all_models,
        "mcnemar": mcnemar,
        "green_ratio_bands": green_ratio_bands,
        "per_species_recall": per_species_recall,
        "feature_shift_medians": feature_shift_medians,
        "phase2_gate_full": phase2_gate_full,
        "phase2_recommendation": phase2_rec,
    }

    json_path = args.reports_dir / "external_cottonweed_comparison.json"
    md_path = args.reports_dir / "external_cottonweed_comparison.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(f"[INFO] Wrote {md_path} and {json_path}")


if __name__ == "__main__":
    main()
