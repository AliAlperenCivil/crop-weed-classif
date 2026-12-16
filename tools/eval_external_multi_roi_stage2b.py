#!/usr/bin/env python3
"""
Stage 2b (Train-Only Group-CV) & Optional Stage 3 (One-Shot Locked Test):
Rich Classical ML (Non-DL) Multi-ROI Evaluation on CropAndWeed Sugar Beet.

Evaluates:
  - Step 2b-1: 12-variant improved classical proposer grid (ExG-ExR fixed physical
               thresholds + ExG-Otsu, 1280px vs native 1920px, low minA), nested 5-fold GroupKFold
  - Step 2b-2: 3 feature tiers (F0=V1 9d, F1=+12 leaf morphology 21d, F2=+36 masked LBP/HSV/VegIdx 57d)
               x 4 classical classifiers (RandomForest, ExtraTrees, HistGradientBoosting, SVM-RBF)
               = 12 combinations on BOTH Oracle GT and End-to-End Matched Proposer ROIs
  - Step 2b-3: Pre-registered K1-K5 Go/No-Go gate check + relative PC->Pi4B latency estimation

Strictly isolates the 59 locked test images unless --final-test is explicitly passed AND K1-K5 ALL PASS.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from classical_features_rich import (
    F0_NAMES,
    F1_NAMES,
    F2_NAMES,
    benchmark_feature_speed,
    extract_all_tiers,
)
from robustness_common import CONFIDENCE_THRESHOLD, verify_cv_service_parity


WORKSPACE_ROOT = Path(r"C:\Uygulamalar\Code\FloraScan-Workspace")
OUT_DIR = WORKSPACE_ROOT / "crop-weed-classif" / "reports" / "external_multi_roi"
MANIFEST_PATH = OUT_DIR / "split_manifest.json"

# Pre-registered Go / No-Go Gates (identical to Stage 2; zero post-hoc loosening)
GATE_K1_MIN_RECALL = 0.75
GATE_K2_MAX_UNMATCHED = 0.40
GATE_K3_MIN_MACRO_F1 = 0.85
GATE_K4_MAX_CROP_FP = 0.02
GATE_K5_MAX_PI_MS = 1000.0

IOU_MATCH_THR = 0.30
IOU_NOISE_THR = 0.10
PI_V1_RF_MS_PER_ROI = 85.89   # ADR-08 physical Pi 4B static V1+RF measurement
PI_PROPOSER_SCALE = 4.0       # Conservative PC->Pi4B OpenCV multiplier estimate
FIXED_PAD = 0.20              # Fixed from Stage 2 train CV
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


def build_proposer_grid_2b() -> list[dict]:
    """Bounded pre-registered 12-variant improved classical proposer grid."""
    grid = []
    for res in (1280, 1920):
        for mask_mode in ("exgr_t00", "exgr_t04", "exg_otsu"):
            for min_area_frac in (0.00010, 0.00025):
                grid.append({
                    "name": f"{mask_mode}|res={res}|minA={min_area_frac:.5f}",
                    "res": res,
                    "mask_mode": mask_mode,
                    "min_area_frac": min_area_frac,
                })
    assert len(grid) == 12
    return grid


def propose_boxes(img_s: np.ndarray, cfg: dict) -> list[tuple[float, float, float, float]]:
    hs, ws = img_s.shape[:2]
    b = img_s[:, :, 0].astype(np.int32)
    g = img_s[:, :, 1].astype(np.int32)
    r = img_s[:, :, 2].astype(np.int32)

    if cfg["mask_mode"] == "exg_otsu":
        exg = np.clip(2 * g - r - b, 0, 255).astype(np.uint8)
        thr, _ = cv.threshold(exg, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        eff_thr = max(18, int(thr))
        mask = np.where(exg >= eff_thr, 255, 0).astype(np.uint8)
    else:
        # ExG - ExR = (2g - r - b) - (1.4r - g) = 3g - 2.4r - b on normalized RGB
        # Scaled x10 integer math: 30*G - 24*R - 10*B > (10*T)*(R+G+B), with dark shadow floor R+G+B > 45
        rgb_sum = r + g + b
        lhs = 30 * g - 24 * r - 10 * b
        if cfg["mask_mode"] == "exgr_t00":
            cond = (rgb_sum > 45) & (lhs > 0)
        else:  # exgr_t04 -> 10*T = 0.4 -> multiply by 5: 5*lhs > 2*rgb_sum
            cond = (rgb_sum > 45) & (5 * lhs > 2 * rgb_sum)
        mask = np.where(cond, 255, 0).astype(np.uint8)

    k_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    c_size = 7 if cfg["res"] == 1280 else 9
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
    n_gt_crop = sum(1 for g in gt_boxes if g[4] == "crop")
    n_gt_weed = sum(1 for g in gt_boxes if g[4] == "weed")
    n_prop = len(prop_boxes)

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

    n_matched_crop = sum(1 for gi in matched_g if gt_boxes[gi][4] == "crop")
    n_matched_weed = sum(1 for gi in matched_g if gt_boxes[gi][4] == "weed")

    unmatched_noise = 0
    for pb in prop_boxes:
        best = max((box_iou(pb, gb[:4]) for gb in gt_boxes), default=0.0)
        if best < IOU_NOISE_THR:
            unmatched_noise += 1

    extra_split = sum(
        1 for pi, pb in enumerate(prop_boxes)
        if pi not in matched_p and max((box_iou(pb, gb[:4]) for gb in gt_boxes), default=0.0) >= IOU_NOISE_THR
    )

    return {
        "n_gt": n_gt,
        "n_gt_crop": n_gt_crop,
        "n_gt_weed": n_gt_weed,
        "n_prop": n_prop,
        "n_matched": len(matched_g),
        "n_matched_crop": n_matched_crop,
        "n_matched_weed": n_matched_weed,
        "n_unmatched_noise": unmatched_noise,
        "n_extra_split": extra_split,
        "matched_pairs": matched_pairs,
    }


def aggregate_proposer_stats(
    per_img: list[dict],
    is_mixed_flags: list[bool],
    times_ms: list[float],
    roi_pi_ms: float = PI_V1_RF_MS_PER_ROI,
) -> dict:
    tot_gt = sum(x["n_gt"] for x in per_img)
    tot_gt_c = sum(x["n_gt_crop"] for x in per_img)
    tot_gt_w = sum(x["n_gt_weed"] for x in per_img)
    tot_m = sum(x["n_matched"] for x in per_img)
    tot_mc = sum(x["n_matched_crop"] for x in per_img)
    tot_mw = sum(x["n_matched_weed"] for x in per_img)
    tot_prop = sum(x["n_prop"] for x in per_img)
    tot_unm = sum(x["n_unmatched_noise"] for x in per_img)
    tot_split = sum(x["n_extra_split"] for x in per_img)

    mix_gt = sum(x["n_gt"] for x, m in zip(per_img, is_mixed_flags) if m)
    mix_m = sum(x["n_matched"] for x, m in zip(per_img, is_mixed_flags) if m)

    n_props = np.array([x["n_prop"] for x in per_img], dtype=float)
    mean_prop = float(np.mean(n_props)) if len(n_props) else 0.0
    p90_prop = float(np.percentile(n_props, 90)) if len(n_props) else 0.0
    mean_ms = float(np.mean(times_ms)) if times_ms else 0.0

    recall = tot_m / tot_gt if tot_gt > 0 else 0.0
    crop_rec = tot_mc / tot_gt_c if tot_gt_c > 0 else 0.0
    weed_rec = tot_mw / tot_gt_w if tot_gt_w > 0 else 0.0
    mixed_rec = mix_m / mix_gt if mix_gt > 0 else 0.0
    unmatched_rate = tot_unm / tot_prop if tot_prop > 0 else 0.0
    split_ratio = (tot_m + tot_split) / max(1, tot_m)
    est_pi_ms = mean_ms * PI_PROPOSER_SCALE + mean_prop * roi_pi_ms

    return {
        "k1_recall": round(recall, 4),
        "k1_mixed_recall": round(mixed_rec, 4),
        "crop_recall": round(crop_rec, 4),
        "weed_recall": round(weed_rec, 4),
        "k2_unmatched_rate": round(unmatched_rate, 4),
        "split_ratio": round(split_ratio, 3),
        "mean_n_roi": round(mean_prop, 2),
        "p90_n_roi": round(p90_prop, 1),
        "pc_proposer_ms": round(mean_ms, 2),
        "k5_est_pi_ms_v1base": round(est_pi_ms, 1),
        "tot_gt": tot_gt,
        "tot_matched": tot_m,
        "tot_matched_crop": tot_mc,
        "tot_matched_weed": tot_mw,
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

    crop_fp_count = int(np.sum((y_true == 0) & (y_pred == 1) & known_mask))
    crop_fp_rate = crop_fp_count / n_crop if n_crop > 0 else 0.0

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


def make_classifiers() -> dict:
    return {
        "RF": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=1, random_state=SEED, n_jobs=-1
        ),
        "ExtraTrees": lambda: ExtraTreesClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=1, random_state=SEED, n_jobs=-1
        ),
        "HGB": lambda: HistGradientBoostingClassifier(
            max_depth=6, max_iter=200, learning_rate=0.08, random_state=SEED
        ),
        "SVM_RBF": lambda: make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=SEED),
        ),
    }


def run_group_cv_model(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    clf_factory,
    n_splits: int = 5,
) -> tuple[dict, float]:
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.zeros((len(y), 2), dtype=float)
    pred_ms_samples: list[float] = []
    for tr_idx, va_idx in gkf.split(X, y, groups):
        clf = clf_factory()
        clf.fit(X[tr_idx], y[tr_idx])
        t0 = time.perf_counter()
        probs = clf.predict_proba(X[va_idx])
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(va_idx))
        pred_ms_samples.append(dt_ms)
        oof_probs[va_idx] = probs
    return evaluate_predictions(y, oof_probs), round(float(np.mean(pred_ms_samples)), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_records = manifest["records"]
    train_records = [r for r in all_records if r["split"] == "train"]
    test_records = [r for r in all_records if r["split"] == "test"] if args.final_test else []

    if not args.final_test:
        assert all(r["split"] == "train" for r in train_records)
        assert len(test_records) == 0, "Test split MUST NOT be loaded in Stage 2b!"

    parity_diff = verify_cv_service_parity(
        [Path(r["image_path"]) for r in train_records[:3]],
        WORKSPACE_ROOT / "FloraScan",
    )
    assert parity_diff == 0.0, f"V1 parity broken: {parity_diff}"
    print(f"[Parity] V1 parity verified (max_abs_diff={parity_diff:.2e}).")
    print(f"[Stage 2b] Loaded {len(train_records)} TRAIN images ({len({r['session'] for r in train_records})} sessions). Test sealed.")

    # Step 2b-1: Improved 12-variant classical proposer grid on train
    grid = build_proposer_grid_2b()
    print(f"\n[Step 2b-1] Evaluating {len(grid)} improved proposer variants (1280px & 1920px)...")

    # Preload native (1920px) and 1280px images once
    imgs_by_res: dict[int, list[tuple[np.ndarray, float, list[tuple[float, float, float, float, str]]]]] = {
        1280: [],
        1920: [],
    }
    for r in train_records:
        im_nat = cv.imread(r["image_path"])
        h, w = im_nat.shape[:2]
        gt_nat = [(b["x1"], b["y1"], b["x2"], b["y2"], b["cls"]) for b in r["boxes"]]
        imgs_by_res[1920].append((im_nat, 1.0, gt_nat))

        sc = 1280.0 / float(max(h, w))
        im_1280 = cv.resize(im_nat, (int(round(w * sc)), int(round(h * sc))), interpolation=cv.INTER_AREA)
        gt_1280 = [(b["x1"] * sc, b["y1"] * sc, b["x2"] * sc, b["y2"] * sc, b["cls"]) for b in r["boxes"]]
        imgs_by_res[1280].append((im_1280, sc, gt_1280))

    is_mixed_train = [r["is_mixed"] for r in train_records]
    train_sessions = np.array([r["session"] for r in train_records])

    proposer_results: dict[str, dict] = {}
    per_cfg_scores: dict[str, list[dict]] = {}
    per_cfg_props: dict[str, list[list[tuple[float, float, float, float]]]] = {}
    per_cfg_times: dict[str, list[float]] = {}

    for cfg in grid:
        nm = cfg["name"]
        cache = imgs_by_res[cfg["res"]]
        scores, props_all, times = [], [], []
        for im_s, _sc, gt_s in cache:
            t0 = time.perf_counter()
            pb = propose_boxes(im_s, cfg)
            times.append((time.perf_counter() - t0) * 1000.0)
            props_all.append(pb)
            scores.append(score_proposals_for_image(gt_s, pb))
        per_cfg_scores[nm] = scores
        per_cfg_props[nm] = props_all
        per_cfg_times[nm] = times
        st = aggregate_proposer_stats(scores, is_mixed_train, times)
        proposer_results[nm] = st
        print(
            f"  {nm:34s} | K1={st['k1_recall']*100:5.1f}% (C:{st['crop_recall']*100:4.1f}% W:{st['weed_recall']*100:4.1f}%) "
            f"| K2={st['k2_unmatched_rate']*100:5.1f}% | N_ROI={st['mean_n_roi']:5.2f} | Pi~{st['k5_est_pi_ms_v1base']:5.0f}ms"
        )

    # Nested 5-fold GroupKFold(session) proposer selection
    gkf = GroupKFold(n_splits=5)
    dummy_idx = np.arange(len(train_records))

    def select_best_proposer(indices: np.ndarray) -> str:
        idx_l = indices.tolist()
        passing, fallback = [], []
        for cfg in grid:
            nm = cfg["name"]
            agg = aggregate_proposer_stats(
                [per_cfg_scores[nm][i] for i in idx_l],
                [is_mixed_train[i] for i in idx_l],
                [per_cfg_times[nm][i] for i in idx_l],
            )
            if agg["k2_unmatched_rate"] <= GATE_K2_MAX_UNMATCHED and agg["k5_est_pi_ms_v1base"] <= GATE_K5_MAX_PI_MS:
                passing.append((agg["k1_recall"], -agg["k2_unmatched_rate"], nm))
            fallback.append((agg["k1_recall"] - 0.5 * agg["k2_unmatched_rate"], nm))
        if passing:
            passing.sort(reverse=True)
            return passing[0][2]
        fallback.sort(reverse=True)
        return fallback[0][1]

    outer_scores, outer_mixed, outer_times = [], [], []
    selected_folds = []
    for fi, (tr_i, va_i) in enumerate(gkf.split(dummy_idx, groups=train_sessions)):
        bnm = select_best_proposer(tr_i)
        selected_folds.append({"fold": fi, "selected": bnm})
        for vi in va_i:
            outer_scores.append(per_cfg_scores[bnm][vi])
            outer_mixed.append(is_mixed_train[vi])
            outer_times.append(per_cfg_times[bnm][vi])

    nested_prop = aggregate_proposer_stats(outer_scores, outer_mixed, outer_times)
    best_prop_name = select_best_proposer(dummy_idx)
    best_prop_cfg = next(c for c in grid if c["name"] == best_prop_name)
    print(f"\n[Step 2b-1 Nested 5-Fold Outer] {nested_prop}")
    print(f"[Step 2b-1 Winner on train] {best_prop_name}")

    # Step 2b-2: Extract F0 (9d), F1 (21d), F2 (57d) for Oracle GT and Matched Proposer ROIs
    print(f"\n[Step 2b-2] Extracting F0/F1/F2 features on Oracle GT and Matched Proposer ROIs (pad={FIXED_PAD})...")
    gt_feats = {"F0": [], "F1": [], "F2": []}
    y_gt, g_gt = [], []
    pr_feats = {"F0": [], "F1": [], "F2": []}
    y_pr, g_pr = [], []
    speed_sample_crops: list[np.ndarray] = []

    best_res = best_prop_cfg["res"]
    for img_idx, r in enumerate(train_records):
        im_nat = imgs_by_res[1920][img_idx][0]
        sc = imgs_by_res[best_res][img_idx][1]
        sess = r["session"]

        for b in r["boxes"]:
            crop = crop_square_roi(im_nat, (b["x1"], b["y1"], b["x2"], b["y2"]), FIXED_PAD)
            if len(speed_sample_crops) < 60:
                speed_sample_crops.append(crop)
            f0, f1, f2 = extract_all_tiers(crop)
            gt_feats["F0"].append(f0)
            gt_feats["F1"].append(f1)
            gt_feats["F2"].append(f2)
            y_gt.append(0 if b["cls"] == "crop" else 1)
            g_gt.append(sess)

        props = per_cfg_props[best_prop_name][img_idx]
        for pi, gi, _iou in per_cfg_scores[best_prop_name][img_idx]["matched_pairs"]:
            px1, py1, px2, py2 = props[pi]
            crop = crop_square_roi(im_nat, (px1 / sc, py1 / sc, px2 / sc, py2 / sc), FIXED_PAD)
            f0, f1, f2 = extract_all_tiers(crop)
            pr_feats["F0"].append(f0)
            pr_feats["F1"].append(f1)
            pr_feats["F2"].append(f2)
            y_pr.append(0 if r["boxes"][gi]["cls"] == "crop" else 1)
            g_pr.append(sess)

    y_gt_arr, g_gt_arr = np.array(y_gt), np.array(g_gt)
    y_pr_arr, g_pr_arr = np.array(y_pr), np.array(g_pr)
    for tier in ("F0", "F1", "F2"):
        gt_feats[tier] = np.array(gt_feats[tier], dtype=np.float64)
        pr_feats[tier] = np.array(pr_feats[tier], dtype=np.float64)

    feat_pc_ms = benchmark_feature_speed(speed_sample_crops, repeats=3)
    print(f"  Feature extraction PC speed (ms/ROI on 60 real crops): {feat_pc_ms}")

    # Run 3 x 4 = 12 combinations on Oracle GT AND Matched Proposer ROIs
    classifiers = make_classifiers()
    oracle_matrix: dict[str, dict] = {}
    matched_matrix: dict[str, dict] = {}
    clf_pc_ms: dict[str, float] = {}

    print("\n[Step 2b-3] Running 3 Feature Tiers x 4 Classifiers = 12 combinations (5-fold GroupKFold)...")
    for tier in ("F0", "F1", "F2"):
        for cname, cfactory in classifiers.items():
            key = f"{tier}|{cname}"
            m_gt, t_gt = run_group_cv_model(gt_feats[tier], y_gt_arr, g_gt_arr, cfactory)
            m_pr, t_pr = run_group_cv_model(pr_feats[tier], y_pr_arr, g_pr_arr, cfactory)
            oracle_matrix[key] = m_gt
            matched_matrix[key] = m_pr
            clf_pc_ms[key] = t_pr
            print(
                f"  {key:16s} | Oracle F1={m_gt['k3_macro_f1']*100:5.1f}% (W:{m_gt['weed_recall']*100:4.1f}%) "
                f"| Matched F1={m_pr['k3_macro_f1']*100:5.1f}% (W:{m_pr['weed_recall']*100:4.1f}% "
                f"CropFP@65={m_pr['k4_crop_fp_at_65']*100:4.2f}% ConfW={m_pr['conf_weed_rec_at_65']*100:4.1f}%)"
            )

    # Select best matched_prop combination strictly on train CV:
    # Filter K4 <= 2.0%, maximize K3 Macro-F1 (tie-break ConfWeedRec @ 0.65)
    all_keys = list(matched_matrix.keys())
    safe_keys = [k for k in all_keys if matched_matrix[k]["k4_crop_fp_at_65"] <= GATE_K4_MAX_CROP_FP]
    pool = safe_keys if safe_keys else all_keys
    best_key = max(pool, key=lambda k: (matched_matrix[k]["k3_macro_f1"], matched_matrix[k]["conf_weed_rec_at_65"]))
    best_tier, best_clf_name = best_key.split("|")
    best_m = matched_matrix[best_key]

    # Honest relative PC->Pi4B latency estimation for winning feature+classifier
    base_pc_roi = feat_pc_ms["F0"] + clf_pc_ms["F0|RF"]
    win_pc_roi = feat_pc_ms[best_tier] + clf_pc_ms[best_key]
    est_roi_pi_ms = PI_V1_RF_MS_PER_ROI * (win_pc_roi / max(1e-6, base_pc_roi))
    est_frame_pi_ms = round(nested_prop["pc_proposer_ms"] * PI_PROPOSER_SCALE + nested_prop["mean_n_roi"] * est_roi_pi_ms, 1)

    # Top 10 feature importances on F2|RF (diagnostic on train)
    rf_diag = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1)
    rf_diag.fit(gt_feats["F2"], y_gt_arr)
    imp = sorted(zip(F2_NAMES, rf_diag.feature_importances_.tolist()), key=lambda x: -x[1])[:12]

    # Pre-registered K1-K5 Go/No-Go gate check
    gates = {
        "K1_recall_ge_75": nested_prop["k1_recall"] >= GATE_K1_MIN_RECALL,
        "K2_unmatched_le_40": nested_prop["k2_unmatched_rate"] <= GATE_K2_MAX_UNMATCHED,
        "K3_macro_f1_ge_85": best_m["k3_macro_f1"] >= GATE_K3_MIN_MACRO_F1,
        "K4_crop_fp_le_2": best_m["k4_crop_fp_at_65"] <= GATE_K4_MAX_CROP_FP,
        "K5_est_pi_le_1000ms": est_frame_pi_ms <= GATE_K5_MAX_PI_MS,
    }
    all_pass = all(gates.values())
    verdict = "GO" if all_pass else "NO-GO"

    payload = {
        "dataset": manifest["dataset"],
        "parity_max_abs_diff": parity_diff,
        "n_train_images": len(train_records),
        "n_train_sessions": len({r["session"] for r in train_records}),
        "proposer_grid_2b": proposer_results,
        "nested_proposer_outer": nested_prop,
        "nested_selected_per_fold": selected_folds,
        "best_proposer_train": best_prop_cfg,
        "feature_pc_ms": feat_pc_ms,
        "clf_pc_ms": clf_pc_ms,
        "oracle_matrix": oracle_matrix,
        "matched_matrix": matched_matrix,
        "best_combo": best_key,
        "best_combo_metrics": best_m,
        "est_roi_pi_ms": round(est_roi_pi_ms, 2),
        "est_frame_pi_ms": est_frame_pi_ms,
        "top12_f2_rf_importances": [(n, round(v, 4)) for n, v in imp],
        "gates": gates,
        "verdict": verdict,
    }

    if args.final_test and not all_pass:
        print("\n[Stage 3 BLOCKED] K1-K5 did not all pass; locked 59 test images remain untouched.")
    elif args.final_test and all_pass:
        print(f"\n[Stage 3 ONE-SHOT FINAL TEST] All gates PASS -> evaluating locked {len(test_records)} test images...")
        # Fit winning model on ALL train matched ROIs
        clf_final = classifiers[best_clf_name]()
        clf_final.fit(pr_feats[best_tier], y_pr_arr)
        tier_idx = {"F0": 0, "F1": 1, "F2": 2}[best_tier]

        te_scores, te_times, te_mixed = [], [], []
        X_te_pr, y_te_pr = [], []
        X_te_gt, y_te_gt = [], []
        for r in test_records:
            im_nat = cv.imread(r["image_path"])
            h, w = im_nat.shape[:2]
            if best_res == 1920:
                im_s, sc = im_nat, 1.0
            else:
                sc = best_res / float(max(h, w))
                im_s = cv.resize(im_nat, (int(round(w * sc)), int(round(h * sc))), interpolation=cv.INTER_AREA)
            gt_s = [(b["x1"] * sc, b["y1"] * sc, b["x2"] * sc, b["y2"] * sc, b["cls"]) for b in r["boxes"]]

            t0 = time.perf_counter()
            pb = propose_boxes(im_s, best_prop_cfg)
            te_times.append((time.perf_counter() - t0) * 1000.0)
            sd = score_proposals_for_image(gt_s, pb)
            te_scores.append(sd)
            te_mixed.append(r["is_mixed"])

            for pi, gi, _iou in sd["matched_pairs"]:
                px1, py1, px2, py2 = pb[pi]
                crop = crop_square_roi(im_nat, (px1 / sc, py1 / sc, px2 / sc, py2 / sc), FIXED_PAD)
                X_te_pr.append(extract_all_tiers(crop)[tier_idx])
                y_te_pr.append(0 if r["boxes"][gi]["cls"] == "crop" else 1)

            for b in r["boxes"]:
                crop = crop_square_roi(im_nat, (b["x1"], b["y1"], b["x2"], b["y2"]), FIXED_PAD)
                X_te_gt.append(extract_all_tiers(crop)[tier_idx])
                y_te_gt.append(0 if b["cls"] == "crop" else 1)

        te_prop = aggregate_proposer_stats(te_scores, te_mixed, te_times, roi_pi_ms=est_roi_pi_ms)
        te_pr = evaluate_predictions(np.array(y_te_pr), clf_final.predict_proba(np.array(X_te_pr)))
        te_gt = evaluate_predictions(np.array(y_te_gt), clf_final.predict_proba(np.array(X_te_gt)))
        payload["final_test"] = {"proposer": te_prop, "matched_cls": te_pr, "oracle_cls": te_gt}
        print("  [Final Test]", payload["final_test"])

    json_path = OUT_DIR / ("stage3b_final_metrics.json" if args.final_test and all_pass else "stage2b_metrics.json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean Markdown report
    lines = [
        f"# Aşama 2b — Zengin Klasik ML (V1-Dışı, Saf CPU) Multi-ROI Raporu (`{verdict}`)",
        "",
        f"> **Protokol:** `CropAndWeed / Sugar beet` temiz alt kümesi, yalnızca `train` (`{len(train_records)}` görsel, `{payload['n_train_sessions']}` oturum, `59` test kilitli), 5-katlı `GroupKFold(session)`, `V1` paritesi doğrulandı (`max_abs_diff={parity_diff:.2e}`).",
        "",
        "## 1. Ön-Kayıtlı `Go / No-Go` Kapıları (`K1–K5`)",
        "",
        "| Kapı | Eşik | Ölçülen (`train` Grup-CV) | Sonuç |",
        "| :--- | :---: | :---: | :---: |",
        f"| `K1` Önerici Yakalama (`Recall @ IoU≥0.30`) | `≥ %75.0` | **`%{nested_prop['k1_recall']*100:.2f}`** (ekin: `%{nested_prop['crop_recall']*100:.1f}`, ot: `%{nested_prop['weed_recall']*100:.1f}`, karışık: `%{nested_prop['k1_mixed_recall']*100:.1f}`) | **{'PASS' if gates['K1_recall_ge_75'] else 'FAIL'}** |",
        f"| `K2` Eşleşmeyen Gürültü (`max_IoU<0.10`) | `≤ %40.0` | **`%{nested_prop['k2_unmatched_rate']*100:.2f}`** | **{'PASS' if gates['K2_unmatched_le_40'] else 'FAIL'}** |",
        f"| `K3` Uçtan Uca ROI `Macro-F1` (`{best_key}`) | `≥ %85.0` | **`%{best_m['k3_macro_f1']*100:.2f}`** (Oracle tavan: `%{oracle_matrix[best_key]['k3_macro_f1']*100:.2f}`) | **{'PASS' if gates['K3_macro_f1_ge_85'] else 'FAIL'}** |",
        f"| `K4` Ekin Koruma (`CropFP @ 0.65`) | `≤ %2.0` | **`%{best_m['k4_crop_fp_at_65']*100:.2f}`** (`{best_m['crop_fp_count']}/{best_m['n_crop']}`) | **{'PASS' if gates['K4_crop_fp_le_2'] else 'FAIL'}** |",
        f"| `K5` Tahmini Pi 4B Süresi (`{best_key}`, `N_ROI={nested_prop['mean_n_roi']}`) | `≤ 1000 ms` | **`{est_frame_pi_ms:.1f} ms`** (`~{est_roi_pi_ms:.1f} ms/ROI`, tahmini) | **{'PASS' if gates['K5_est_pi_le_1000ms'] else 'FAIL'}** |",
        "",
        f"- **Genel Karar:** **`{verdict}`**",
        f"- **`0.65` Eşiği Detayı (`{best_key}`):** Güvenli Doğruluk `%{best_m['conf_acc_at_65']*100:.2f}`, Güvenli Ot Duyarlılığı `%{best_m['conf_weed_rec_at_65']*100:.2f}`, Belirsiz (`unknown`) `%{best_m['unknown_rate']*100:.2f}` (`{best_m['unknown_total']}` ROI = `{best_m['unknown_crop']}` ekin + `{best_m['unknown_weed']}` ot).",
        "",
        "## 2. Adım 2b-1 — İyileştirilmiş 12-Varyant Önerici Sonuçları (`train`)",
        "",
        "| Varyant | `K1` Recall | Ekin Rec | Ot Rec | Karışık Rec | `K2` Eşleşmeyen | Bölünme | Ort `N_ROI` (P90) | PC (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for nm, st in proposer_results.items():
        mk = " **(seçilen)**" if nm == best_prop_name else ""
        lines.append(
            f"| `{nm}`{mk} | %{st['k1_recall']*100:.2f} | %{st['crop_recall']*100:.1f} | %{st['weed_recall']*100:.1f} | "
            f"%{st['k1_mixed_recall']*100:.1f} | %{st['k2_unmatched_rate']*100:.2f} | {st['split_ratio']:.2f} | "
            f"{st['mean_n_roi']} ({st['p90_n_roi']}) | {st['pc_proposer_ms']} |"
        )

    lines.extend([
        "",
        "## 3. Adım 2b-2 — `3` Öznitelik Bloğu × `4` Klasik Sınıflandırıcı Ablasyonu (`5`-Katlı `GroupKFold`)",
        "",
        f"*(Öznitelik PC hızı: `F0={feat_pc_ms['F0']} ms`, `F1={feat_pc_ms['F1']} ms`, `F2={feat_pc_ms['F2']} ms` / ROI)*",
        "",
        "| Kombinasyon | Oracle GT `Macro-F1` (`W Rec`) | Eşleşmiş ROI Acc | Eşleşmiş `Macro-F1` | `Crop Rec` | `Weed Rec` | `CropFP @0.65` | `ConfWeed @0.65` | `Unk` (`C / W`) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for k in all_keys:
        o = oracle_matrix[k]
        m = matched_matrix[k]
        mk = " **(seçilen)**" if k == best_key else ""
        lines.append(
            f"| `{k}`{mk} | %{o['k3_macro_f1']*100:.2f} (`%{o['weed_recall']*100:.1f}`) | %{m['accuracy']*100:.2f} | "
            f"**%{m['k3_macro_f1']*100:.2f}** | %{m['crop_recall']*100:.1f} | %{m['weed_recall']*100:.1f} | "
            f"%{m['k4_crop_fp_at_65']*100:.2f} | %{m['conf_weed_rec_at_65']*100:.1f} | "
            f"%{m['unknown_rate']*100:.1f} (`{m['unknown_crop']}/{m['unknown_weed']}`) |"
        )

    lines.extend([
        "",
        "## 4. `F2` En Önemli 12 Öznitelik (`RandomForest` Üzerinde, Yalnızca `train`)",
        "",
        "| Sıra | Öznitelik | Önem |",
        "| ---: | :--- | ---: |",
    ])
    for idx_i, (fn, fv) in enumerate(imp, 1):
        lines.append(f"| {idx_i} | `{fn}` | {fv:.4f} |")

    md_path = OUT_DIR / "stage2b_rich_classical_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Stage 2b Done] Verdict={verdict} | Report -> {md_path}")


if __name__ == "__main__":
    main()
