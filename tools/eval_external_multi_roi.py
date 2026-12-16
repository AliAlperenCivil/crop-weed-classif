#!/usr/bin/env python3
"""
Stage 2 (Train-Only Group-CV) & Optional Stage 3 (One-Shot Locked Test):
Classical ML Multi-ROI (Region Proposer + V1 Feature Extractor + Random Forest)
Feasibility Evaluation on CropAndWeed Sugar Beet Clean Subset.

Strictly enforces:
  - Production 6-file V1 parity untouched (imports extract_features_from_array from robustness_common.py)
  - Without --final-test, split == "test" records are NEVER loaded or inspected
  - Pre-registered Go/No-Go gates (K1-K5) evaluated strictly via 5-fold GroupKFold(session) on train
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold

from robustness_common import (
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    LOWER_GREEN,
    UPPER_GREEN,
    extract_features_from_array,
    verify_cv_service_parity,
)


WORKSPACE_ROOT = Path(r"C:\Uygulamalar\Code\FloraScan-Workspace")
OUT_DIR = WORKSPACE_ROOT / "crop-weed-classif" / "reports" / "external_multi_roi"
MANIFEST_PATH = OUT_DIR / "split_manifest.json"

# Pre-registered Go / No-Go Gates (from approved implementation_plan.md)
GATE_K1_MIN_RECALL = 0.75        # Recall @ IoU >= 0.30
GATE_K2_MAX_UNMATCHED = 0.40     # Unmatched proposals (max_IoU < 0.10)
GATE_K3_MIN_MACRO_F1 = 0.85      # Cropped ROI Macro-F1
GATE_K4_MAX_CROP_FP = 0.02       # CropFP @ 0.65 (crops misclassified as weed >= 0.65)
GATE_K5_MAX_PI_MS = 1000.0       # Estimated Pi 4B per-frame latency (ms)

IOU_MATCH_THR = 0.30
IOU_NOISE_THR = 0.10
PI_MS_PER_ROI = 85.89            # ADR-08 physical Pi 4B V1 static ROI baseline
PI_PROPOSER_SCALE = 4.0          # Conservative PC->Pi4B OpenCV scale estimate
PROPOSER_LONG_EDGE = 1280
SEED = 42


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return inter / denom if denom > 0.0 else 0.0


def build_proposer_grid() -> list[dict]:
    """Bounded pre-registered 12-variant classical proposer grid."""
    grid = []
    for mask_mode in ("hsv", "exg_otsu"):
        for morph_mode in ("light", "medium"):
            for min_area_frac in (0.0003, 0.0006, 0.0012):
                grid.append({
                    "name": f"{mask_mode}|{morph_mode}|minA={min_area_frac:.4f}",
                    "mask_mode": mask_mode,
                    "morph_mode": morph_mode,
                    "min_area_frac": min_area_frac,
                })
    assert len(grid) == 12
    return grid


def propose_boxes_on_scaled(img_s: np.ndarray, cfg: dict) -> list[tuple[float, float, float, float]]:
    hs, ws = img_s.shape[:2]
    if cfg["mask_mode"] == "hsv":
        hsv = cv.cvtColor(img_s, cv.COLOR_BGR2HSV)
        mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    else:
        # Excess Green (ExG = 2G - R - B) + Otsu with floor >= 20
        b = img_s[:, :, 0].astype(np.int16)
        g = img_s[:, :, 1].astype(np.int16)
        r = img_s[:, :, 2].astype(np.int16)
        exg = np.clip(2 * g - r - b, 0, 255).astype(np.uint8)
        thr, _ = cv.threshold(exg, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        eff_thr = max(20, int(thr))
        mask = np.where(exg >= eff_thr, 255, 0).astype(np.uint8)

    k_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    c_size = 7 if cfg["morph_mode"] == "light" else 11
    k_close = cv.getStructuringElement(cv.MORPH_ELLIPSE, (c_size, c_size))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, k_open)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k_close)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    min_area = cfg["min_area_frac"] * float(hs * ws)
    boxes: list[tuple[float, float, float, float]] = []
    for cnt in contours:
        if cv.contourArea(cnt) < min_area:
            continue
        x, y, w, h = cv.boundingRect(cnt)
        pad_x = int(round(0.05 * w))
        pad_y = int(round(0.05 * h))
        boxes.append((
            float(max(0, x - pad_x)),
            float(max(0, y - pad_y)),
            float(min(ws, x + w + pad_x)),
            float(min(hs, y + h + pad_y)),
        ))
    return boxes


def score_proposals_for_image(
    gt_boxes: list[tuple[float, float, float, float, str]],
    prop_boxes: list[tuple[float, float, float, float]],
) -> dict:
    n_gt = len(gt_boxes)
    n_prop = len(prop_boxes)

    # Greedy 1-to-1 matching by IoU >= 0.30 for Recall & matched ROI pairs
    pairs = []
    for pi, pb in enumerate(prop_boxes):
        for gi, gb in enumerate(gt_boxes):
            iou = box_iou(pb, gb[:4])
            if iou >= IOU_MATCH_THR:
                pairs.append((iou, pi, gi))
    pairs.sort(key=lambda x: -x[0])

    matched_g = set()
    matched_p = set()
    matched_pairs: list[tuple[int, int, float]] = []
    for iou, pi, gi in pairs:
        if pi not in matched_p and gi not in matched_g:
            matched_p.add(pi)
            matched_g.add(gi)
            matched_pairs.append((pi, gi, iou))

    # Unmatched noise proposals (max_IoU with ANY GT < 0.10)
    unmatched_noise = 0
    for pb in prop_boxes:
        best = max((box_iou(pb, gb[:4]) for gb in gt_boxes), default=0.0)
        if best < IOU_NOISE_THR:
            unmatched_noise += 1

    # Split count: proposals with IoU >= 0.10 to any GT that are NOT in 1-to-1 match
    extra_split = sum(
        1 for pi, pb in enumerate(prop_boxes)
        if pi not in matched_p and max((box_iou(pb, gb[:4]) for gb in gt_boxes), default=0.0) >= IOU_NOISE_THR
    )

    return {
        "n_gt": n_gt,
        "n_prop": n_prop,
        "n_matched": len(matched_g),
        "n_unmatched_noise": unmatched_noise,
        "n_extra_split": extra_split,
        "matched_pairs": matched_pairs,
    }


def aggregate_proposer_stats(per_img: list[dict], is_mixed_flags: list[bool], times_ms: list[float]) -> dict:
    tot_gt = sum(x["n_gt"] for x in per_img)
    tot_matched = sum(x["n_matched"] for x in per_img)
    tot_prop = sum(x["n_prop"] for x in per_img)
    tot_unm = sum(x["n_unmatched_noise"] for x in per_img)
    tot_split = sum(x["n_extra_split"] for x in per_img)

    mix_gt = sum(x["n_gt"] for x, m in zip(per_img, is_mixed_flags) if m)
    mix_matched = sum(x["n_matched"] for x, m in zip(per_img, is_mixed_flags) if m)

    n_props = np.array([x["n_prop"] for x in per_img], dtype=float)
    mean_prop = float(np.mean(n_props)) if len(n_props) else 0.0
    p90_prop = float(np.percentile(n_props, 90)) if len(n_props) else 0.0
    mean_ms = float(np.mean(times_ms)) if times_ms else 0.0

    recall = tot_matched / tot_gt if tot_gt > 0 else 0.0
    mixed_recall = mix_matched / mix_gt if mix_gt > 0 else 0.0
    unmatched_rate = tot_unm / tot_prop if tot_prop > 0 else 0.0
    split_ratio = (tot_matched + tot_split) / max(1, tot_matched)
    est_pi_ms = mean_ms * PI_PROPOSER_SCALE + mean_prop * PI_MS_PER_ROI

    return {
        "k1_recall": round(recall, 4),
        "k1_mixed_recall": round(mixed_recall, 4),
        "k2_unmatched_rate": round(unmatched_rate, 4),
        "split_ratio": round(split_ratio, 3),
        "mean_n_roi": round(mean_prop, 2),
        "p90_n_roi": round(p90_prop, 1),
        "pc_proposer_ms": round(mean_ms, 2),
        "k5_est_pi_ms": round(est_pi_ms, 1),
        "tot_gt": tot_gt,
        "tot_matched": tot_matched,
        "tot_prop": tot_prop,
    }


def crop_square_roi(img: np.ndarray, box_xyxy: tuple[float, float, float, float], pad_frac: float) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    side = max(bw, bh) * (1.0 + 2.0 * pad_frac)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    ix1 = max(0, int(round(cx - side / 2.0)))
    iy1 = max(0, int(round(cy - side / 2.0)))
    ix2 = min(w, int(round(cx + side / 2.0)))
    iy2 = min(h, int(round(cy + side / 2.0)))
    crop = img[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return np.zeros((128, 128, 3), dtype=np.uint8)
    return crop


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, thr: float = CONFIDENCE_THRESHOLD) -> dict:
    # class 0 = crop, class 1 = weed
    y_pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    crop_rec = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    weed_rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))

    known_mask = conf >= thr
    unk_mask = ~known_mask

    n_total = len(y_true)
    n_crop = int(np.sum(y_true == 0))
    n_weed = int(np.sum(y_true == 1))

    n_unk = int(np.sum(unk_mask))
    n_unk_crop = int(np.sum(unk_mask & (y_true == 0)))
    n_unk_weed = int(np.sum(unk_mask & (y_true == 1)))

    # CropFP @ thr: fraction of ALL crops predicted as weed with conf >= thr
    crop_fp_count = int(np.sum((y_true == 0) & (y_pred == 1) & known_mask))
    crop_fp_rate = crop_fp_count / n_crop if n_crop > 0 else 0.0

    # ConfWeedRec @ thr: fraction of ALL weeds predicted as weed with conf >= thr
    conf_weed_tp = int(np.sum((y_true == 1) & (y_pred == 1) & known_mask))
    conf_weed_rec = conf_weed_tp / n_weed if n_weed > 0 else 0.0

    conf_acc = float(accuracy_score(y_true[known_mask], y_pred[known_mask])) if int(np.sum(known_mask)) > 0 else 0.0

    return {
        "n_rois": n_total,
        "n_crop": n_crop,
        "n_weed": n_weed,
        "accuracy": round(acc, 4),
        "k3_macro_f1": round(macro_f1, 4),
        "crop_recall": round(crop_rec, 4),
        "weed_recall": round(weed_rec, 4),
        "k4_crop_fp_at_65": round(crop_fp_rate, 4),
        "crop_fp_count": crop_fp_count,
        "conf_acc_at_65": round(conf_acc, 4),
        "conf_weed_rec_at_65": round(conf_weed_rec, 4),
        "unknown_rate": round(n_unk / max(1, n_total), 4),
        "unknown_total": n_unk,
        "unknown_crop": n_unk_crop,
        "unknown_weed": n_unk_weed,
    }


def run_group_cv_rf(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    class_weight: str | None = None,
    n_splits: int = 5,
) -> dict:
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.zeros((len(y), 2), dtype=float)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=1,
            class_weight=class_weight,
            random_state=SEED,
            n_jobs=-1,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X[va_idx])
    return evaluate_predictions(y, oof_probs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true", help="Run ONE-SHOT final test ONLY after K1-K5 PASS.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_records = manifest["records"]
    train_records = [r for r in all_records if r["split"] == "train"]
    test_records = [r for r in all_records if r["split"] == "test"] if args.final_test else []

    if not args.final_test:
        assert all(r["split"] == "train" for r in train_records)
        assert len(test_records) == 0, "Test records must NEVER be loaded in Stage 2!"

    # Verify V1 parity with production cv_service before running anything
    parity_diff = verify_cv_service_parity(
        [Path(r["image_path"]) for r in train_records[:3]],
        WORKSPACE_ROOT / "FloraScan",
    )
    assert parity_diff == 0.0, f"V1 feature parity broken: {parity_diff}"
    print(f"[Parity] V1 extract_features_from_array parity verified (max_abs_diff={parity_diff:.2e}).")

    print(f"[Stage 2] Loaded {len(train_records)} TRAIN images ({len({r['session'] for r in train_records})} sessions). Test isolated.")

    # Step 2a: Pre-load resized images for proposer grid & evaluate all 12 variants on train
    grid = build_proposer_grid()
    print(f"[Step 2a] Evaluating {len(grid)} proposer variants on {len(train_records)} train images at {PROPOSER_LONG_EDGE}px...")

    scaled_cache: list[tuple[np.ndarray, float, list[tuple[float, float, float, float, str]]]] = []
    for r in train_records:
        im = cv.imread(r["image_path"])
        h, w = im.shape[:2]
        sc = PROPOSER_LONG_EDGE / float(max(h, w))
        im_s = cv.resize(im, (int(round(w * sc)), int(round(h * sc))), interpolation=cv.INTER_AREA)
        gt_s = [(b["x1"] * sc, b["y1"] * sc, b["x2"] * sc, b["y2"] * sc, b["cls"]) for b in r["boxes"]]
        scaled_cache.append((im_s, sc, gt_s))

    is_mixed_train = [r["is_mixed"] for r in train_records]
    train_sessions = np.array([r["session"] for r in train_records])

    proposer_results: dict[str, dict] = {}
    per_cfg_img_scores: dict[str, list[dict]] = {}
    per_cfg_props: dict[str, list[list[tuple[float, float, float, float]]]] = {}
    per_cfg_times: dict[str, list[float]] = {}

    for cfg in grid:
        name = cfg["name"]
        img_scores = []
        img_props = []
        img_times = []
        for im_s, _sc, gt_s in scaled_cache:
            t0 = time.perf_counter()
            props = propose_boxes_on_scaled(im_s, cfg)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            img_times.append(dt_ms)
            img_props.append(props)
            img_scores.append(score_proposals_for_image(gt_s, props))
        per_cfg_img_scores[name] = img_scores
        per_cfg_props[name] = img_props
        per_cfg_times[name] = img_times
        proposer_results[name] = aggregate_proposer_stats(img_scores, is_mixed_train, img_times)
        st = proposer_results[name]
        print(
            f"  {name:34s} | K1={st['k1_recall']*100:5.1f}% (mix {st['k1_mixed_recall']*100:5.1f}%) "
            f"| K2={st['k2_unmatched_rate']*100:5.1f}% | N_ROI={st['mean_n_roi']:4.2f} | Pi={st['k5_est_pi_ms']:5.0f}ms"
        )

    # Nested 5-fold GroupKFold proposer selection on train (zero optimism bias)
    gkf = GroupKFold(n_splits=5)
    dummy_idx = np.arange(len(train_records))
    outer_scores = []
    outer_mixed = []
    outer_times = []
    selected_per_fold = []

    def select_best_cfg(indices: np.ndarray) -> str:
        idx_list = indices.tolist()
        passing = []
        fallback = []
        for cfg in grid:
            nm = cfg["name"]
            agg = aggregate_proposer_stats(
                [per_cfg_img_scores[nm][i] for i in idx_list],
                [is_mixed_train[i] for i in idx_list],
                [per_cfg_times[nm][i] for i in idx_list],
            )
            if agg["k2_unmatched_rate"] <= GATE_K2_MAX_UNMATCHED and agg["k5_est_pi_ms"] <= GATE_K5_MAX_PI_MS:
                passing.append((agg["k1_recall"], -agg["k2_unmatched_rate"], nm))
            fallback.append((agg["k1_recall"] - 0.5 * agg["k2_unmatched_rate"], nm))
        if passing:
            passing.sort(reverse=True)
            return passing[0][2]
        fallback.sort(reverse=True)
        return fallback[0][1]

    for fold_i, (tr_i, va_i) in enumerate(gkf.split(dummy_idx, groups=train_sessions)):
        best_nm = select_best_cfg(tr_i)
        selected_per_fold.append({"fold": fold_i, "selected": best_nm})
        for vi in va_i:
            outer_scores.append(per_cfg_img_scores[best_nm][vi])
            outer_mixed.append(is_mixed_train[vi])
            outer_times.append(per_cfg_times[best_nm][vi])

    nested_proposer_summary = aggregate_proposer_stats(outer_scores, outer_mixed, outer_times)
    overall_best_cfg_name = select_best_cfg(dummy_idx)
    overall_best_cfg = next(c for c in grid if c["name"] == overall_best_cfg_name)
    print(f"\n[Step 2a Nested 5-Fold Outer] {nested_proposer_summary}")
    print(f"[Step 2a Winner on full train] {overall_best_cfg_name}")

    # Step 2b: V1 ROI Feature Extraction & 5-fold GroupKFold RF on train
    print("\n[Step 2b] Extracting V1 features on TRAIN ROIs (Oracle GT & Matched Proposer)...")
    cls_results: dict[str, dict] = {}

    for pad in (0.20, 0.40):
        X_gt, y_gt, g_gt = [], [], []
        X_pr, y_pr, g_pr = [], [], []

        for img_idx, r in enumerate(train_records):
            im = cv.imread(r["image_path"])
            h, w = im.shape[:2]
            sc = PROPOSER_LONG_EDGE / float(max(h, w))
            sess = r["session"]

            # Oracle GT boxes
            for b in r["boxes"]:
                crop = crop_square_roi(im, (b["x1"], b["y1"], b["x2"], b["y2"]), pad)
                X_gt.append(extract_features_from_array(crop))
                y_gt.append(0 if b["cls"] == "crop" else 1)
                g_gt.append(sess)

            # Matched Proposer boxes (from overall_best_cfg; scaled back to native coords)
            props = per_cfg_props[overall_best_cfg_name][img_idx]
            mpairs = per_cfg_img_scores[overall_best_cfg_name][img_idx]["matched_pairs"]
            for pi, gi, _iou in mpairs:
                px1, py1, px2, py2 = props[pi]
                nat_box = (px1 / sc, py1 / sc, px2 / sc, py2 / sc)
                crop = crop_square_roi(im, nat_box, pad)
                X_pr.append(extract_features_from_array(crop))
                y_pr.append(0 if r["boxes"][gi]["cls"] == "crop" else 1)
                g_pr.append(sess)

        X_gt_arr, y_gt_arr, g_gt_arr = np.array(X_gt), np.array(y_gt), np.array(g_gt)
        X_pr_arr, y_pr_arr, g_pr_arr = np.array(X_pr), np.array(y_pr), np.array(g_pr)

        for cw in (None, "balanced"):
            cw_tag = "none" if cw is None else "balanced"
            k_gt = f"oracle_gt|pad={pad:.2f}|cw={cw_tag}"
            k_pr = f"matched_prop|pad={pad:.2f}|cw={cw_tag}"
            cls_results[k_gt] = run_group_cv_rf(X_gt_arr, y_gt_arr, g_gt_arr, class_weight=cw)
            cls_results[k_pr] = run_group_cv_rf(X_pr_arr, y_pr_arr, g_pr_arr, class_weight=cw)
            print(
                f"  {k_gt:34s} | F1={cls_results[k_gt]['k3_macro_f1']*100:5.1f}% "
                f"| CropFP@65={cls_results[k_gt]['k4_crop_fp_at_65']*100:4.2f}% "
                f"| Unk={cls_results[k_gt]['unknown_rate']*100:4.1f}% "
                f"(C:{cls_results[k_gt]['unknown_crop']}/W:{cls_results[k_gt]['unknown_weed']})"
            )
            print(
                f"  {k_pr:34s} | F1={cls_results[k_pr]['k3_macro_f1']*100:5.1f}% "
                f"| CropFP@65={cls_results[k_pr]['k4_crop_fp_at_65']*100:4.2f}% "
                f"| Unk={cls_results[k_pr]['unknown_rate']*100:4.1f}% "
                f"(C:{cls_results[k_pr]['unknown_crop']}/W:{cls_results[k_pr]['unknown_weed']})"
            )

    # Pick best matched_prop classifier config strictly on train CV (maximize K3 subject to K4 <= 2.0%)
    mp_keys = [k for k in cls_results if k.startswith("matched_prop|")]
    passing_cls = [k for k in mp_keys if cls_results[k]["k4_crop_fp_at_65"] <= GATE_K4_MAX_CROP_FP]
    if passing_cls:
        best_cls_key = max(passing_cls, key=lambda k: cls_results[k]["k3_macro_f1"])
    else:
        best_cls_key = max(mp_keys, key=lambda k: cls_results[k]["k3_macro_f1"])
    best_cls = cls_results[best_cls_key]

    # Gate verdict (using nested outer proposer metrics + best matched_prop CV metrics)
    gates = {
        "K1_recall_ge_75": nested_proposer_summary["k1_recall"] >= GATE_K1_MIN_RECALL,
        "K2_unmatched_le_40": nested_proposer_summary["k2_unmatched_rate"] <= GATE_K2_MAX_UNMATCHED,
        "K3_macro_f1_ge_85": best_cls["k3_macro_f1"] >= GATE_K3_MIN_MACRO_F1,
        "K4_crop_fp_le_2": best_cls["k4_crop_fp_at_65"] <= GATE_K4_MAX_CROP_FP,
        "K5_est_pi_le_1000ms": nested_proposer_summary["k5_est_pi_ms"] <= GATE_K5_MAX_PI_MS,
    }
    all_pass = all(gates.values())
    verdict = "GO" if all_pass else "NO-GO"

    payload = {
        "dataset": manifest["dataset"],
        "parity_max_abs_diff": parity_diff,
        "n_train_images": len(train_records),
        "n_train_sessions": len({r["session"] for r in train_records}),
        "proposer_grid_train": proposer_results,
        "nested_proposer_outer": nested_proposer_summary,
        "nested_selected_per_fold": selected_per_fold,
        "best_proposer_full_train": overall_best_cfg,
        "classifier_cv_train": cls_results,
        "best_classifier_key": best_cls_key,
        "best_classifier_metrics": best_cls,
        "gates": gates,
        "verdict": verdict,
    }

    # Optional Stage 3: One-shot locked test evaluation (ONLY if --final-test AND all_pass)
    final_test_payload = None
    if args.final_test:
        if not all_pass:
            print("\n[Stage 3 BLOCKED] Cannot run --final-test because Stage 2 gates did NOT all pass!")
        else:
            print(f"\n[Stage 3 ONE-SHOT FINAL TEST] Running locked test split (n={len(test_records)})...")
            pad_val = float(best_cls_key.split("|")[1].split("=")[1])
            cw_str = best_cls_key.split("|")[2].split("=")[1]
            cw_val = None if cw_str == "none" else "balanced"

            # Fit final RF on ALL train matched_prop ROIs
            X_tr_f, y_tr_f = [], []
            for img_idx, r in enumerate(train_records):
                im = cv.imread(r["image_path"])
                h, w = im.shape[:2]
                sc = PROPOSER_LONG_EDGE / float(max(h, w))
                props = per_cfg_props[overall_best_cfg_name][img_idx]
                for pi, gi, _iou in per_cfg_img_scores[overall_best_cfg_name][img_idx]["matched_pairs"]:
                    px1, py1, px2, py2 = props[pi]
                    crop = crop_square_roi(im, (px1 / sc, py1 / sc, px2 / sc, py2 / sc), pad_val)
                    X_tr_f.append(extract_features_from_array(crop))
                    y_tr_f.append(0 if r["boxes"][gi]["cls"] == "crop" else 1)

            clf_final = RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=1, class_weight=cw_val, random_state=SEED, n_jobs=-1
            )
            clf_final.fit(np.array(X_tr_f), np.array(y_tr_f))

            # Evaluate proposer & classifier ONCE on locked test split
            te_scores, te_times, te_mixed = [], [], []
            X_te_pr, y_te_pr = [], []
            X_te_gt, y_te_gt = [], []
            for r in test_records:
                im = cv.imread(r["image_path"])
                h, w = im.shape[:2]
                sc = PROPOSER_LONG_EDGE / float(max(h, w))
                im_s = cv.resize(im, (int(round(w * sc)), int(round(h * sc))), interpolation=cv.INTER_AREA)
                gt_s = [(b["x1"] * sc, b["y1"] * sc, b["x2"] * sc, b["y2"] * sc, b["cls"]) for b in r["boxes"]]

                t0 = time.perf_counter()
                props = propose_boxes_on_scaled(im_s, overall_best_cfg)
                te_times.append((time.perf_counter() - t0) * 1000.0)
                sc_dict = score_proposals_for_image(gt_s, props)
                te_scores.append(sc_dict)
                te_mixed.append(r["is_mixed"])

                for pi, gi, _iou in sc_dict["matched_pairs"]:
                    px1, py1, px2, py2 = props[pi]
                    crop = crop_square_roi(im, (px1 / sc, py1 / sc, px2 / sc, py2 / sc), pad_val)
                    X_te_pr.append(extract_features_from_array(crop))
                    y_te_pr.append(0 if r["boxes"][gi]["cls"] == "crop" else 1)

                for b in r["boxes"]:
                    crop = crop_square_roi(im, (b["x1"], b["y1"], b["x2"], b["y2"]), pad_val)
                    X_te_gt.append(extract_features_from_array(crop))
                    y_te_gt.append(0 if b["cls"] == "crop" else 1)

            te_prop_agg = aggregate_proposer_stats(te_scores, te_mixed, te_times)
            te_pr_metrics = evaluate_predictions(np.array(y_te_pr), clf_final.predict_proba(np.array(X_te_pr)))
            te_gt_metrics = evaluate_predictions(np.array(y_te_gt), clf_final.predict_proba(np.array(X_te_gt)))

            final_test_payload = {
                "n_test_images": len(test_records),
                "n_test_sessions": len({r["session"] for r in test_records}),
                "proposer": te_prop_agg,
                "matched_prop_cls": te_pr_metrics,
                "oracle_gt_cls": te_gt_metrics,
            }
            payload["final_test"] = final_test_payload
            print("  [Final Test Proposer]", te_prop_agg)
            print("  [Final Test Matched ROI]", te_pr_metrics)
            print("  [Final Test Oracle GT]", te_gt_metrics)

    # Save JSON + Markdown
    json_path = OUT_DIR / ("stage3_final_metrics.json" if args.final_test else "stage2_metrics.json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# Aşama 2 — CropAndWeed (`Sugar beet` Temiz Alt Küme) Klasik ML Multi-ROI Raporu (`{verdict}`)",
        "",
        f"> **Protokol:** Yalnızca `train` bölmesi (`{len(train_records)}` görsel, `{payload['n_train_sessions']}` oturum), 5-katlı oturum-gruplu CV (`GroupKFold`), `V1` paritesi doğrulandı (`max_abs_diff={parity_diff:.2e}`).",
        "",
        "## 1. Ön-Kayıtlı `Go / No-Go` Kapı Sonuçları (`K1–K5`)",
        "",
        "| Kapı | Eşik | Ölçülen (`train` Grup-CV) | Sonuç |",
        "| :--- | :---: | :---: | :---: |",
        f"| `K1` Önerici Yakalama (`Recall @ IoU≥0.30`) | `≥ %75.0` | **`%{nested_proposer_summary['k1_recall']*100:.2f}`** (karışık: `%{nested_proposer_summary['k1_mixed_recall']*100:.2f}`) | **{'PASS' if gates['K1_recall_ge_75'] else 'FAIL'}** |",
        f"| `K2` Eşleşmeyen Kutu Oranı (`max_IoU<0.10`) | `≤ %40.0` | **`%{nested_proposer_summary['k2_unmatched_rate']*100:.2f}`** | **{'PASS' if gates['K2_unmatched_le_40'] else 'FAIL'}** |",
        f"| `K3` Kırpılmış ROI `Macro-F1` (`{best_cls_key}`) | `≥ %85.0` | **`%{best_cls['k3_macro_f1']*100:.2f}`** | **{'PASS' if gates['K3_macro_f1_ge_85'] else 'FAIL'}** |",
        f"| `K4` Ekin Koruma (`CropFP @ 0.65`) | `≤ %2.0` | **`%{best_cls['k4_crop_fp_at_65']*100:.2f}`** (`{best_cls['crop_fp_count']}/{best_cls['n_crop']}`) | **{'PASS' if gates['K4_crop_fp_le_2'] else 'FAIL'}** |",
        f"| `K5` Tahmini Pi 4B Kare Süresi (`mean N_ROI={nested_proposer_summary['mean_n_roi']}`) | `≤ 1000 ms` | **`{nested_proposer_summary['k5_est_pi_ms']:.1f} ms`** (tahmini) | **{'PASS' if gates['K5_est_pi_le_1000ms'] else 'FAIL'}** |",
        "",
        f"- **Genel Karar:** **`{verdict}`**",
        f"- **`0.65` Eşiği Detayı (`{best_cls_key}`):** Güvenli Doğruluk `%{best_cls['conf_acc_at_65']*100:.2f}`, Güvenli Ot Duyarlılığı `%{best_cls['conf_weed_rec_at_65']*100:.2f}`, Belirsiz (`unknown`) `%{best_cls['unknown_rate']*100:.2f}` (`{best_cls['unknown_total']}` ROI = `{best_cls['unknown_crop']}` ekin + `{best_cls['unknown_weed']}` ot).",
        "",
        "## 2. Önerici 12-Varyant Izgara Özeti (`train`, `1280 px`)",
        "",
        "| Varyant | `K1` Recall | Karışık Recall | `K2` Eşleşmeyen | Bölünme | Ort `N_ROI` (P90) | PC (ms) | Tahmini Pi (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for nm, st in proposer_results.items():
        mark = " **(seçilen)**" if nm == overall_best_cfg_name else ""
        md_lines.append(
            f"| `{nm}`{mark} | %{st['k1_recall']*100:.2f} | %{st['k1_mixed_recall']*100:.2f} | "
            f"%{st['k2_unmatched_rate']*100:.2f} | {st['split_ratio']:.2f} | "
            f"{st['mean_n_roi']} ({st['p90_n_roi']}) | {st['pc_proposer_ms']} | {st['k5_est_pi_ms']} |"
        )

    md_lines.extend([
        "",
        "## 3. ROI Sınıflandırma (`V1` + RF, 5-Katlı Oturum-Gruplu CV)",
        "",
        "| Mod & Ayar | ROI (`C/W`) | Acc | `Macro-F1` | `Crop Rec` | `Weed Rec` | `CropFP @0.65` | `ConfAcc` | `Unk` (`C / W`) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for k, m in cls_results.items():
        md_lines.append(
            f"| `{k}` | {m['n_rois']} (`{m['n_crop']}/{m['n_weed']}`) | %{m['accuracy']*100:.2f} | "
            f"%{m['k3_macro_f1']*100:.2f} | %{m['crop_recall']*100:.2f} | %{m['weed_recall']*100:.2f} | "
            f"%{m['k4_crop_fp_at_65']*100:.2f} | %{m['conf_acc_at_65']*100:.2f} | "
            f"%{m['unknown_rate']*100:.1f} (`{m['unknown_crop']}/{m['unknown_weed']}`) |"
        )

    if final_test_payload:
        fp = final_test_payload["proposer"]
        fc = final_test_payload["matched_prop_cls"]
        fg = final_test_payload["oracle_gt_cls"]
        md_lines.extend([
            "",
            "## 4. Aşama 3 — Kilitli Test Bölmesi Tek Seferlik Nihai Sonuçlar",
            "",
            f"- **Test Kapsamı:** `{final_test_payload['n_test_images']}` görsel, `{final_test_payload['n_test_sessions']}` ayrı oturum (sıfır sızıntı).",
            f"- **Önerici (`{overall_best_cfg_name}`):** `K1` Recall **`%{fp['k1_recall']*100:.2f}`** (karışık `%{fp['k1_mixed_recall']*100:.2f}`), `K2` Eşleşmeyen **`%{fp['k2_unmatched_rate']*100:.2f}`**, Ort `N_ROI={fp['mean_n_roi']}`, Tahmini Pi **`{fp['k5_est_pi_ms']:.1f} ms`**.",
            f"- **Uçtan Uca Eşleşmiş ROI (`V1` RF):** Acc `%{fc['accuracy']*100:.2f}`, **`Macro-F1 %{fc['k3_macro_f1']*100:.2f}`**, `Crop Rec %{fc['crop_recall']*100:.2f}`, `Weed Rec %{fc['weed_recall']*100:.2f}`, **`CropFP @0.65 %{fc['k4_crop_fp_at_65']*100:.2f}`** (`{fc['crop_fp_count']}/{fc['n_crop']}`), `ConfAcc %{fc['conf_acc_at_65']*100:.2f}`, `Unk %{fc['unknown_rate']*100:.1f}` (`{fc['unknown_crop']}` ekin / `{fc['unknown_weed']}` ot).",
            f"- **Oracle GT ROI (Üst Sınır):** Acc `%{fg['accuracy']*100:.2f}`, `Macro-F1 %{fg['k3_macro_f1']*100:.2f}`, `CropFP @0.65 %{fg['k4_crop_fp_at_65']*100:.2f}`.",
        ])

    md_path = OUT_DIR / ("stage3_final_test_report.md" if args.final_test else "stage2_train_cv_report.md")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[Done] Verdict={verdict} | Report -> {md_path}")


if __name__ == "__main__":
    main()
