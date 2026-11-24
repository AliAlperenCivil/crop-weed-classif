#!/usr/bin/env python3
"""
Phase 1-1 (Read-Only): Robustness & Shortcut-Learning Stress Tests for FloraScan.

Evaluates the production model (FloraScan/flora_model.joblib) on dataset_clean/test (57 images)
under soil perturbations, plant removal (descriptive), and camera scale shifts, plus a
281-image background-only probe with permutation testing to detect shortcut learning.

Does NOT modify any production code, model file, or dataset directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score, permutation_test_score

from robustness_common import (
    BACKGROUND_FEATURE_IDX,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    extract_features_from_array,
    green_mask,
    load_split,
    summarize,
    verify_cv_service_parity,
)


# ---------------------------------------------------------------------------
# Perturbation transforms (applied on full 512x512 BGR image before 128x128)
# ---------------------------------------------------------------------------

def perturb_soil_brightness(img: np.ndarray, v_scale: float, s_scale: float = 1.0, s_add: float = 0.0) -> np.ndarray:
    mask = green_mask(img, dilate_px=3)
    soil = mask == 0
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV).astype(np.float32)
    if s_scale != 1.0 or s_add != 0.0:
        hsv[:, :, 1][soil] = np.clip(hsv[:, :, 1][soil] * s_scale + s_add, 0.0, 255.0)
    hsv[:, :, 2][soil] = np.clip(hsv[:, :, 2][soil] * v_scale, 0.0, 255.0)
    return cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2BGR)


def perturb_soil_blur(img: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    mask = green_mask(img, dilate_px=3)
    blurred = cv.GaussianBlur(img, (0, 0), sigmaX=sigma)
    return np.where(mask[..., None] > 0, img, blurred)


def perturb_remove_plant(img: np.ndarray) -> np.ndarray:
    mask = green_mask(img, dilate_px=5)
    soil = mask == 0
    filled = img.copy()
    if np.any(soil) and np.any(mask > 0):
        med_bgr = np.median(img[soil], axis=0).astype(np.uint8)
        filled[mask > 0] = med_bgr
        filled = cv.inpaint(filled, mask, 5, cv.INPAINT_TELEA)
    return filled


def perturb_zoom_in(img: np.ndarray, crop_frac: float) -> np.ndarray:
    """Keep center (1 - crop_frac) of width and height, resize back to original size."""
    h, w = img.shape[:2]
    margin_y = int(round(h * (crop_frac / 2.0)))
    margin_x = int(round(w * (crop_frac / 2.0)))
    cropped = img[margin_y : h - margin_y, margin_x : w - margin_x]
    return cv.resize(cropped, (w, h), interpolation=cv.INTER_LINEAR)


def perturb_zoom_out(img: np.ndarray, shrink_frac: float = 0.20) -> np.ndarray:
    """Shrink image to (1 - shrink_frac) and reflect-pad back to original size (no black bars)."""
    h, w = img.shape[:2]
    new_w = int(round(w * (1.0 - shrink_frac)))
    new_h = int(round(h * (1.0 - shrink_frac)))
    small = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)
    pad_top = (h - new_h) // 2
    pad_bot = h - new_h - pad_top
    pad_left = (w - new_w) // 2
    pad_right = w - new_w - pad_left
    return cv.copyMakeBorder(small, pad_top, pad_bot, pad_left, pad_right, cv.BORDER_REFLECT_101)


SCENARIOS = [
    ("baseline", "Original (sanity check)", "base", lambda im: im),
    ("a1_soil_bright_+30", "Soil brightness +30%", "soil", lambda im: perturb_soil_brightness(im, v_scale=1.30)),
    ("a2_soil_dark_-30", "Soil brightness -30%", "soil", lambda im: perturb_soil_brightness(im, v_scale=0.70)),
    ("a3_soil_wet", "Wet soil (V×0.60, S×1.25+10)", "soil", lambda im: perturb_soil_brightness(im, v_scale=0.60, s_scale=1.25, s_add=10.0)),
    ("a4_soil_blur", "Soil Gaussian blur (σ=3)", "soil", lambda im: perturb_soil_blur(im, sigma=3.0)),
    ("b1_plant_removed", "Plant removed (descriptive)", "plant_removed", perturb_remove_plant),
    ("c1_zoom_in_20", "Zoom-in 20% (center 80% crop)", "scale", lambda im: perturb_zoom_in(im, 0.20)),
    ("c2_zoom_in_30", "Zoom-in 30% (center 70% crop)", "scale", lambda im: perturb_zoom_in(im, 0.30)),
    ("c3_zoom_out_20", "Zoom-out 20% (reflect pad)", "scale", lambda im: perturb_zoom_out(im, 0.20)),
]


def run_background_probe(
    all_images: list[np.ndarray],
    all_y: np.ndarray,
    n_repeats: int,
    n_perm: int,
    seed: int,
) -> dict:
    """
    (b2) Shortcut-learning probe on all 281 unique images:
      - Main probe: plant removed + 6 background (whole-frame) features
      - Ref 1: original images + 6 whole-frame features
      - Ref 2: original images + all 9 features
    """
    print(f"[INFO] Extracting features for 281-image background probe (n_repeats={n_repeats}, n_perm={n_perm})...")
    X_orig_9 = np.array([extract_features_from_array(im) for im in all_images], dtype=np.float64)
    X_orig_6 = X_orig_9[:, BACKGROUND_FEATURE_IDX]

    X_bg_full = np.array(
        [extract_features_from_array(perturb_remove_plant(im)) for im in all_images],
        dtype=np.float64,
    )
    X_bg_6 = X_bg_full[:, BACKGROUND_FEATURE_IDX]

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    perm_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    variants = [
        ("plant_removed_6bg", "Plant removed (b1)", "6 bg features (H/S/V, GLCM, HOG)", X_bg_6),
        ("ref1_original_6bg", "Original image (Ref 1)", "6 whole-frame features (H/S/V, GLCM, HOG)", X_orig_6),
        ("ref2_original_9all", "Original image (Ref 2)", "All 9 features", X_orig_9),
    ]

    probe_results = {}
    for key, input_desc, feat_desc, X_mat in variants:
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        bal = cross_val_score(clf, X_mat, all_y, cv=rskf, scoring="balanced_accuracy", n_jobs=-1)
        auc = cross_val_score(clf, X_mat, all_y, cv=rskf, scoring="roc_auc", n_jobs=-1)

        clf_perm = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        perm_score, _, perm_pval = permutation_test_score(
            clf_perm,
            X_mat,
            all_y,
            cv=perm_cv,
            scoring="roc_auc",
            n_permutations=n_perm,
            random_state=seed,
            n_jobs=-1,
        )
        probe_results[key] = {
            "input_desc": input_desc,
            "feat_desc": feat_desc,
            "n_samples": int(len(all_y)),
            "n_repeats": int(n_repeats),
            "n_permutations": int(n_perm),
            "balanced_acc_mean": float(bal.mean()),
            "balanced_acc_std": float(bal.std()),
            "roc_auc_mean": float(auc.mean()),
            "roc_auc_std": float(auc.std()),
            "perm_roc_auc": float(perm_score),
            "perm_p_value": float(perm_pval),
        }
        print(
            f"  [PROBE] {key:20s}: bal_acc={bal.mean()*100:.2f}% ± {bal.std()*100:.2f}%, "
            f"auc={auc.mean():.4f} ± {auc.std():.4f}, perm_p={perm_pval:.4f}"
        )

    return probe_results


def evaluate_phase2_flags(scenario_results: dict, probe_results: dict) -> dict:
    """Evaluate pre-registered Phase 2(a) thresholds without changing anything."""
    base_correct = scenario_results["baseline"]["n_correct"]
    soil_keys = ["a1_soil_bright_+30", "a2_soil_dark_-30", "a3_soil_wet", "a4_soil_blur"]

    # 1) Probe check
    p = probe_results["plant_removed_6bg"]
    p_bal = p["balanced_acc_mean"]
    p_auc = p["roc_auc_mean"]
    p_val = p["perm_p_value"]
    if p_val >= 0.05 or (p_bal < 0.60 and p_auc < 0.65):
        probe_flag = "PASS"
    elif (p_bal > 0.70 or p_auc > 0.75) and p_val < 0.05:
        probe_flag = "FAIL"
    else:
        probe_flag = "WARN"

    # 2) Worst soil accuracy drop (in image count)
    worst_drop_key = max(soil_keys, key=lambda k: base_correct - scenario_results[k]["n_correct"])
    worst_drop = base_correct - scenario_results[worst_drop_key]["n_correct"]
    if worst_drop <= 3:
        drop_flag = "PASS"
    elif worst_drop <= 6:
        drop_flag = "WARN"
    else:
        drop_flag = "FAIL"

    # 3) Worst soil flip rate
    worst_flip_key = max(soil_keys, key=lambda k: scenario_results[k]["flip_rate"])
    worst_flip = scenario_results[worst_flip_key]["flip_rate"]
    if worst_flip <= 0.10:
        flip_flag = "PASS"
    elif worst_flip <= 0.20:
        flip_flag = "WARN"
    else:
        flip_flag = "FAIL"

    flags = [probe_flag, drop_flag, flip_flag]
    if "FAIL" in flags:
        overall = "RECOMMEND_MASKED_FEATURES"
    elif flags.count("WARN") >= 2:
        overall = "OPTIONAL_MASKED_FEATURES"
    else:
        overall = "NO_CHANGE_NEEDED"

    return {
        "probe": {"flag": probe_flag, "bal_acc": p_bal, "roc_auc": p_auc, "p_value": p_val},
        "worst_soil_acc_drop": {"flag": drop_flag, "scenario": worst_drop_key, "drop_images": int(worst_drop)},
        "worst_soil_flip_rate": {"flag": flip_flag, "scenario": worst_flip_key, "flip_rate": float(worst_flip)},
        "overall_gate_2a": overall,
    }


def save_stress_examples(
    test_paths: list[Path],
    test_images: list[np.ndarray],
    test_y: np.ndarray,
    out_dir: Path,
) -> None:
    """Save 3 visual examples (2 crop + 1 weed) per perturbation scenario for manual inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    crop_idxs = [i for i, y in enumerate(test_y) if y == 0]
    weed_idxs = [i for i, y in enumerate(test_y) if y == 1]
    sample_idxs = [crop_idxs[0], crop_idxs[len(crop_idxs) // 2], weed_idxs[0]]

    for scen_id, scen_label, _, fn in SCENARIOS:
        if scen_id == "baseline":
            continue
        fig, axes = plt.subplots(len(sample_idxs), 2, figsize=(7, 3.2 * len(sample_idxs)))
        for row, idx in enumerate(sample_idxs):
            orig = test_images[idx]
            pert = fn(orig)
            cls_name = CLASS_NAMES[int(test_y[idx])]
            axes[row, 0].imshow(cv.cvtColor(cv.resize(orig, (224, 224)), cv.COLOR_BGR2RGB))
            axes[row, 0].set_title(f"Original: {test_paths[idx].name} ({cls_name})", fontsize=8)
            axes[row, 0].axis("off")

            axes[row, 1].imshow(cv.cvtColor(cv.resize(pert, (224, 224)), cv.COLOR_BGR2RGB))
            axes[row, 1].set_title(f"{scen_id}: {scen_label}", fontsize=8)
            axes[row, 1].axis("off")

        plt.tight_layout()
        plt.savefig(out_dir / f"{scen_id}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    print(f"[INFO] Saved visual perturbation examples to {out_dir}")


def flag_icon(flag: str) -> str:
    return {"PASS": "✅ Gerek yok", "WARN": "⚠️ Sınırda", "FAIL": "❌ Gerekli"}[flag]


def render_markdown(
    scenario_results: dict,
    probe_results: dict,
    gate: dict,
    parity_max_diff: float,
    quick: bool,
) -> str:
    base = scenario_results["baseline"]
    mode_tag = " *(QUICK MODE — 3×5 CV, 50 perms)*" if quick else " *(FULL MODE — 10×5 CV, 200 perms)*"
    lines = [
        f"# FloraScan — Robustness & Shortcut-Learning Stress Test Report{mode_tag}",
        "",
        f"- **Model:** `FloraScan/flora_model.joblib` (read-only)",
        f"- **Test set:** `dataset_clean/test` (`57` images: `41 crop`, `16 weed`)",
        f"- **Extractor parity guard (`cv_service`):** PASS (`max_abs_diff = {parity_max_diff:.2e}`)",
        "",
        "## 1. Stress Test Summary (`dataset_clean/test`, n=57)",
        "",
        "| Scenario | Raw Acc (k/57) | Balanced Acc | Macro-F1 | Weed Recall | Unknown @0.65 | Confident Acc | Flip Rate | Mean Conf Δ | Δ Acc vs Baseline |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scen_id, scen_label, _, _ in SCENARIOS:
        r = scenario_results[scen_id]
        conf_str = f"{r['confident_acc']*100:.2f}% ({r['n_confident']})" if r["confident_acc"] is not None else "—"
        delta_acc = (r["raw_acc"] - base["raw_acc"]) * 100.0
        delta_imgs = r["n_correct"] - base["n_correct"]
        lines.append(
            f"| **{scen_id}** ({scen_label}) | "
            f"**{r['raw_acc']*100:.2f}%** ({r['n_correct']}/{r['n_total']}) | "
            f"{r['balanced_acc']*100:.2f}% | {r['macro_f1']*100:.2f}% | "
            f"{r['weed_recall']*100:.2f}% | {r['unknown_rate']*100:.1f}% ({r['n_unknown']}) | "
            f"{conf_str} | {r['flip_rate']*100:.1f}% | {r['mean_conf_drop']:+.4f} | "
            f"{delta_acc:+.2f} pts ({delta_imgs:+d}) |"
        )

    lines.extend([
        "",
        "## 2. Soil Perturbation Mask-Stability Check (a1–a4)",
        "",
        "Verifies that soil-only perturbations left plant green mask (`green_ratio`, `contour_count`) unchanged:",
        "",
        "| Scenario | Median |Δ `green_ratio`| | Max |Δ `green_ratio`| | Median |Δ `contour_count`| | Status |",
        "| :--- | ---: | ---: | ---: | :---: |",
    ])
    for scen_id in ("a1_soil_bright_+30", "a2_soil_dark_-30", "a3_soil_wet", "a4_soil_blur"):
        r = scenario_results[scen_id]
        st = "✅ OK" if r["median_abs_delta_green_ratio"] <= 0.005 else "⚠️ Soil leaked into green HSV range"
        lines.append(
            f"| `{scen_id}` | {r['median_abs_delta_green_ratio']:.5f} | "
            f"{r['max_abs_delta_green_ratio']:.5f} | {r['median_abs_delta_contour_count']:.2f} | {st} |"
        )

    b1 = scenario_results["b1_plant_removed"]
    pc = b1["pred_counts"]
    lines.extend([
        "",
        "## 3. Plant-Removed Production Model Behavior (`b1_plant_removed` — Descriptive Only)",
        "",
        "> Because removing green pixels sets `green_ratio=0, contour_count=0, area=0` (out-of-distribution for the production RF), this table is purely descriptive; shortcut evidence comes from the **(b2) probe** below.",
        "",
        f"- Predicted at `threshold=0.65`: `crop = {pc['crop']}`, `weed = {pc['weed']}`, `unknown = {pc['unknown']}`",
        f"- Raw argmax accuracy: `{b1['raw_acc']*100:.2f}%` ({b1['n_correct']}/57) | Balanced accuracy: `{b1['balanced_acc']*100:.2f}%`",
        "",
        "## 4. Background-Only Shortcut Probe (`b2`, all 281 unique images)",
        "",
        "A separate balanced RF (`max_depth=6`, `class_weight='balanced'`) evaluated with repeated 5-fold CV and permutation testing:",
        "",
        "| Input | Features | Balanced Acc (mean ± std) | ROC-AUC (mean ± std) | Permuted 5-Fold AUC | Permutation p-value |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for key in ("plant_removed_6bg", "ref1_original_6bg", "ref2_original_9all"):
        p = probe_results[key]
        lines.append(
            f"| **{p['input_desc']}** | {p['feat_desc']} | "
            f"{p['balanced_acc_mean']*100:.2f}% ± {p['balanced_acc_std']*100:.2f}% | "
            f"**{p['roc_auc_mean']:.4f}** ± {p['roc_auc_std']:.4f} | "
            f"{p['perm_roc_auc']:.4f} | **{p['perm_p_value']:.4f}** |"
        )

    lines.extend([
        "",
        "## 5. Camera Distance / Scale Test Confound Check (`c1–c3`)",
        "",
        "| Scenario | Raw Acc | Balanced Acc | Flip Rate | `plant_cropped_out` (`gr < 0.5×orig`) | Preds (`crop/weed/unk`) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
    ])
    for scen_id in ("c1_zoom_in_20", "c2_zoom_in_30", "c3_zoom_out_20"):
        r = scenario_results[scen_id]
        c = r["pred_counts"]
        lines.append(
            f"| `{scen_id}` | {r['raw_acc']*100:.2f}% ({r['n_correct']}/57) | "
            f"{r['balanced_acc']*100:.2f}% | {r['flip_rate']*100:.1f}% | "
            f"{r['plant_cropped_out_count']}/57 | {c['crop']} / {c['weed']} / {c['unknown']} |"
        )

    g_p = gate["probe"]
    g_d = gate["worst_soil_acc_drop"]
    g_f = gate["worst_soil_flip_rate"]
    lines.extend([
        "",
        "## 6. Phase 2(a) Decision Gate Flags (Pre-Registered Thresholds — Read-Only)",
        "",
        "| Criterion | Measured Value | Flag |",
        "| :--- | :--- | :---: |",
        f"| (b2) Probe Balanced Acc / ROC-AUC (p-value) | `{g_p['bal_acc']*100:.2f}%` / `{g_p['roc_auc']:.4f}` (`p={g_p['p_value']:.4f}`) | {flag_icon(g_p['flag'])} |",
        f"| (a1–a4) Worst soil accuracy drop vs baseline | `{g_d['drop_images']}` images (`{g_d['scenario']}`) | {flag_icon(g_d['flag'])} |",
        f"| (a1–a4) Worst soil flip rate | `{g_f['flip_rate']*100:.1f}%` (`{g_f['scenario']}`) | {flag_icon(g_f['flag'])} |",
        "",
        f"**Gate 2(a) Automatic Recommendation:** `{gate['overall_gate_2a']}` *(diagnostic text only; no production file modified)*.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    workspace_root = repo_root.parent
    parser = argparse.ArgumentParser(description="Run Phase 1-1 robustness and shortcut-learning stress tests.")
    parser.add_argument("--model", type=Path, default=workspace_root / "FloraScan" / "flora_model.joblib")
    parser.add_argument("--dataset", type=Path, default=repo_root / "archive" / "agri_data" / "dataset_clean")
    parser.add_argument("--reports-dir", type=Path, default=repo_root / "reports")
    parser.add_argument("--quick", action="store_true", help="Use 3x5 CV and 50 permutations for fast smoke testing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-examples", action="store_true", help="Save 3 visual examples per scenario to reports/stress_examples/.")
    args = parser.parse_args()

    test_paths, test_y = load_split(args.dataset, "test")
    train_paths, train_y = load_split(args.dataset, "train")

    # Mandatory parity guard against FloraScan/backend/services/cv_service.py
    parity_diff = verify_cv_service_parity(test_paths, workspace_root / "FloraScan")
    print(f"[PASS] Parity guard vs cv_service verified on {len(test_paths)} test images (max_abs_diff={parity_diff:.2e})")

    model = joblib.load(args.model)
    test_images = [cv.imread(str(p)) for p in test_paths]
    train_images = [cv.imread(str(p)) for p in train_paths]

    # Run baseline first
    base_feats = np.array([extract_features_from_array(im) for im in test_images], dtype=np.float64)
    base_proba = model.predict_proba(base_feats)
    base_pred = np.argmax(base_proba, axis=1)
    base_true_p = base_proba[np.arange(len(test_y)), test_y]
    base_gr = base_feats[:, 3]
    base_cc = base_feats[:, 4]

    scenario_results: dict[str, dict] = {}
    for scen_id, scen_label, group, fn in SCENARIOS:
        if scen_id == "baseline":
            feats = base_feats
            proba = base_proba
        else:
            feats = np.array([extract_features_from_array(fn(im)) for im in test_images], dtype=np.float64)
            proba = model.predict_proba(feats)

        pred = np.argmax(proba, axis=1)
        true_p = proba[np.arange(len(test_y)), test_y]
        extra = {
            "label": scen_label,
            "group": group,
            "flip_rate": float(np.mean(pred != base_pred)),
            "mean_conf_drop": float(np.mean(base_true_p - true_p)),
        }
        if group == "soil":
            d_gr = np.abs(feats[:, 3] - base_gr)
            d_cc = np.abs(feats[:, 4] - base_cc)
            extra["median_abs_delta_green_ratio"] = float(np.median(d_gr))
            extra["max_abs_delta_green_ratio"] = float(np.max(d_gr))
            extra["median_abs_delta_contour_count"] = float(np.median(d_cc))
        if group == "scale":
            cropped_out = feats[:, 3] < (0.5 * base_gr)
            extra["plant_cropped_out_count"] = int(np.sum(cropped_out))
            extra["plant_cropped_out_files"] = [test_paths[i].name for i in np.where(cropped_out)[0]]

        res = summarize(test_y, proba, threshold=CONFIDENCE_THRESHOLD, extra=extra)
        scenario_results[scen_id] = res
        print(
            f"[SCEN] {scen_id:20s}: acc={res['raw_acc']*100:6.2f}% ({res['n_correct']}/57) "
            f"bal={res['balanced_acc']*100:6.2f}% f1={res['macro_f1']*100:6.2f}% "
            f"unk={res['unknown_rate']*100:5.1f}% flip={res['flip_rate']*100:5.1f}%"
        )

    assert scenario_results["baseline"]["n_correct"] == 54, (
        f"Baseline sanity check failed: expected 54/57, got {scenario_results['baseline']['n_correct']}/57"
    )

    if args.save_examples:
        save_stress_examples(test_paths, test_images, test_y, args.reports_dir / "stress_examples")

    # (b2) 281-image background probe
    all_images = train_images + test_images
    all_y = np.concatenate([train_y, test_y])
    n_repeats = 3 if args.quick else 10
    n_perm = 50 if args.quick else 200
    probe_results = run_background_probe(all_images, all_y, n_repeats=n_repeats, n_perm=n_perm, seed=args.seed)

    gate = evaluate_phase2_flags(scenario_results, probe_results)

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "quick_mode": args.quick,
        "seed": args.seed,
        "parity_max_abs_diff": parity_diff,
        "scenarios": scenario_results,
        "background_probe": probe_results,
        "phase2_gate_2a": gate,
    }
    json_path = args.reports_dir / "robustness_stress_test.json"
    md_path = args.reports_dir / "robustness_stress_test.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = render_markdown(scenario_results, probe_results, gate, parity_diff, args.quick)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[INFO] Wrote {md_path} and {json_path}")


if __name__ == "__main__":
    main()
