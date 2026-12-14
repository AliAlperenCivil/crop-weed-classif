#!/usr/bin/env python3
"""
Stage 1 (Read-Only Diagnostics): Non-Deep-Learning Multi-ROI + V1 Evaluation.

Strictly isolated to dataset_clean/train (n = 224 images; the 57-image holdout
test split is NEVER touched or loaded).

Evaluates:
  1) K1 / K2: OpenCV multi-contour proposal quality (exact robot_edge.py HSV
     mask + morphology, returning ALL significant contours) vs YOLO GT boxes
     (plus single largest-contour baseline for direct comparison).
  2) K3 / K4: Zero-leakage 10x5 image-grouped CV where whole-frame V1 RF is
     trained strictly on train-fold whole frames and evaluated on val-fold:
       (a) whole frames (reference)
       (b) GT boxes cropped 1:1 with padding p in {0.10, 0.25, 0.40, 0.60}
       (c) OpenCV matched contour ROIs (IoU >= 0.30) with same paddings
     Also logs production flora_model.joblib predictions strictly as an
     informational in-sample sanity check (never used for Go/No-Go).
  3) Feature-shift diagnostics: 9-feature distributions (mean, std, median,
     SMD, two-sample KS statistic) comparing whole frames vs padded GT ROIs.
  4) Baseline B: Fixed 3x3 grid + V1 (localization + classification).
  5) Case study on the sole mixed-class image in train (agri_0_1852.jpeg).

Does NOT modify any production model, feature extractor, dataset, or DECISIONS.md.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold

from robustness_common import (
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    FEATURE_NAMES,
    extract_features_from_array,
    verify_cv_service_parity,
)


MIN_GREEN_RATIO = 0.03
PADDINGS = (0.10, 0.25, 0.40, 0.60)
IOU_MATCH_THR = 0.30
IOU_STRICT_THR = 0.50
IOU_NOISE_THR = 0.10

# Pre-registered Go / No-Go thresholds (Stage 1 criteria)
GATE_K1_MIN_RECALL = 0.75
GATE_K2A_MAX_SPLIT = 2.0
GATE_K2B_MAX_FP_PROP = 0.50
GATE_K3_MAX_F1_DROP = 0.08  # 8.0 percentage points
GATE_K4_MAX_CROP_FP = 0.02  # 2.0%


@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    label: int  # 0=crop, 1=weed


@dataclass
class ImageRecord:
    idx: int
    group_id: int
    filename: str
    path: Path
    image_label: int  # 0=crop, 1=weed (from manifest.final_label)
    has_mixed_txt: bool
    corrected: bool
    width: int
    height: int
    gt_boxes: list[Box]


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def box_center(b: tuple[int, int, int, int]) -> tuple[float, float]:
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


def point_in_box(pt: tuple[float, float], b: tuple[int, int, int, int]) -> bool:
    return (b[0] <= pt[0] <= b[2]) and (b[1] <= pt[1] <= b[3])


def load_train_records(repo_root: Path) -> list[ImageRecord]:
    """
    Load strictly the 224 dataset_clean/train images paired with raw YOLO boxes.
    For single-class images, box class IDs are overridden with manifest.final_label
    so the 34 verified label corrections are honored consistently.
    For mixed-class images (has_mixed_txt == True), per-box YOLO class IDs are preserved.
    """
    manifest_path = repo_root / "reports" / "dataset_clean_manifest.csv"
    train_root = repo_root / "archive" / "agri_data" / "dataset_clean" / "train"
    raw_dir = repo_root / "archive" / "agri_data" / "data"

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

    rows.sort(key=lambda r: (0 if r["final_label"] == "crop" else 1, r["representative"]))
    assert len(rows) == 224, f"Expected 224 train images, got {len(rows)}"

    records: list[ImageRecord] = []
    for idx, r in enumerate(rows):
        fn = r["representative"]
        lbl_str = r["final_label"]
        img_label = 0 if lbl_str == "crop" else 1
        img_path = train_root / lbl_str / fn
        assert img_path.is_file(), f"Missing train image: {img_path}"

        img = cv.imread(str(img_path))
        assert img is not None, f"Unreadable train image: {img_path}"
        h, w = img.shape[:2]

        txt_path = raw_dir / f"{Path(fn).stem}.txt"
        assert txt_path.is_file(), f"Missing YOLO txt: {txt_path}"
        raw_lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        raw_classes = {int(ln.split()[0]) for ln in raw_lines}
        has_mixed = len(raw_classes) > 1
        corrected = bool(r["corrections_applied"].strip() or r["overrides_applied"].strip())

        gt_boxes: list[Box] = []
        for line in raw_lines:
            parts = line.split()
            raw_cls = int(parts[0])
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            x1 = int(round((cx - bw / 2.0) * w))
            y1 = int(round((cy - bh / 2.0) * h))
            x2 = int(round((cx + bw / 2.0) * w))
            y2 = int(round((cy + bh / 2.0) * h))
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))
            box_cls = raw_cls if has_mixed else img_label
            gt_boxes.append(Box(x1=x1, y1=y1, x2=x2, y2=y2, label=box_cls))

        assert len(gt_boxes) > 0, f"Empty GT boxes for {fn}"
        records.append(
            ImageRecord(
                idx=idx,
                group_id=int(r["group_id"]),
                filename=fn,
                path=img_path,
                image_label=img_label,
                has_mixed_txt=has_mixed,
                corrected=corrected,
                width=w,
                height=h,
                gt_boxes=gt_boxes,
            )
        )
    return records


def propose_contours_robot_edge(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Exact OpenCV HSV + morphology pipeline from FloraScan/edge/robot_edge.py
    (lines 78-121), returning ALL significant contours instead of only the largest.
    Sorted descending by contour area (so proposals[0] == robot_edge largest_contour).
    """
    h, w = img.shape[:2]
    total_area = h * w

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    lower_green = np.array([25, 35, 35], dtype=np.uint8)
    upper_green = np.array([90, 255, 255], dtype=np.uint8)
    mask = cv.inRange(hsv, lower_green, upper_green)

    k_size = max(5, int(min(h, w) * 0.015)) | 1
    open_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_size, k_size))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, open_kernel)

    close_k_size = max(7, int(min(h, w) * 0.025)) | 1
    close_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (close_k_size, close_k_size))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, close_kernel)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    min_area = total_area * 0.003
    significant = [c for c in contours if cv.contourArea(c) >= min_area]

    if not significant:
        largest = max(contours, key=cv.contourArea)
        if cv.contourArea(largest) > 50:
            significant = [largest]
        else:
            return []

    significant.sort(key=cv.contourArea, reverse=True)
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in significant:
        lx, ly, lw, lh = cv.boundingRect(cnt)
        pad_x = int(lw * 0.05)
        pad_y = int(lh * 0.05)
        x1 = max(0, lx - pad_x)
        y1 = max(0, ly - pad_y)
        x2 = min(w, x1 + min(w - x1, lw + 2 * pad_x))
        y2 = min(h, y1 + min(h - y1, lh + 2 * pad_y))
        if x2 > x1 and y2 > y1:
            boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes


def crop_square_roi(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    pad_ratio: float,
) -> np.ndarray:
    """
    Crop a 1:1 square window centered on `box` with `pad_ratio` fractional margin
    on each side (side = max(bw, bh) * (1 + 2 * pad_ratio)), shifted inside image
    bounds when possible to preserve square aspect ratio without synthetic borders.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    side = int(round(max(bw, bh) * (1.0 + 2.0 * pad_ratio)))
    side = max(16, min(side, min(h, w)))

    sx1 = int(round(cx - side / 2.0))
    sy1 = int(round(cy - side / 2.0))
    sx1 = max(0, min(w - side, sx1))
    sy1 = max(0, min(h - side, sy1))
    sx2 = sx1 + side
    sy2 = sy1 + side
    return img[sy1:sy2, sx1:sx2]


def evaluate_proposals(
    records: list[ImageRecord],
    proposals_by_img: list[list[tuple[int, int, int, int]]],
    label: str,
) -> dict:
    """
    Compute K1 (GT recall @ IoU >= 0.30 & >= 0.50), K2a (over-segmentation /
    matched contours per GT box), and K2b (false-positive proposal rates).
    Also breaks down single-box vs multi-box images and returns matched proposal
    pairs (img_idx, prop_box, gt_label, iou) for Stage 1 downstream ROI classification.
    """
    total_gt = 0
    total_props = 0
    gt_hit_30 = 0
    gt_hit_50 = 0
    gt_center_hit = 0

    single_gt, single_hit_30 = 0, 0
    multi_gt, multi_hit_30 = 0, 0
    crop_gt, crop_hit_30 = 0, 0
    weed_gt, weed_hit_30 = 0, 0

    # K2a: for every GT box, count how many proposals overlap it (IoU >= 0.05 or center inside GT)
    # and how many proposals match it at IoU >= 0.30
    split_counts_overlap: list[int] = []
    split_counts_iou30: list[int] = []
    best_ious: list[float] = []

    # K2b: proposals that fail to reach IoU >= 0.30 (strict) or IoU >= 0.10 (pure background noise)
    prop_unmatched_30 = 0
    prop_unmatched_10 = 0
    matched_pairs: list[dict] = []

    for rec, props in zip(records, proposals_by_img):
        gt_tuples = [(b.x1, b.y1, b.x2, b.y2) for b in rec.gt_boxes]
        n_g = len(gt_tuples)
        n_p = len(props)
        total_gt += n_g
        total_props += n_p

        iou_mat = np.zeros((n_g, n_p), dtype=np.float64)
        for gi, gb in enumerate(gt_tuples):
            for pi, pb in enumerate(props):
                iou_mat[gi, pi] = box_iou(gb, pb)

        # GT-centric metrics (K1, K2a)
        for gi, (gb, box_obj) in enumerate(zip(gt_tuples, rec.gt_boxes)):
            row = iou_mat[gi] if n_p > 0 else np.array([], dtype=np.float64)
            best_i = float(np.max(row)) if n_p > 0 else 0.0
            best_ious.append(best_i)

            hit30 = best_i >= IOU_MATCH_THR
            hit50 = best_i >= IOU_STRICT_THR
            c_hit = any(point_in_box(box_center(pb), gb) for pb in props)

            if hit30:
                gt_hit_30 += 1
            if hit50:
                gt_hit_50 += 1
            if c_hit:
                gt_center_hit += 1

            if n_g == 1:
                single_gt += 1
                single_hit_30 += int(hit30)
            else:
                multi_gt += 1
                multi_hit_30 += int(hit30)

            if box_obj.label == 0:
                crop_gt += 1
                crop_hit_30 += int(hit30)
            else:
                weed_gt += 1
                weed_hit_30 += int(hit30)

            # Split count: proposals whose center falls in GT OR IoU >= 0.05
            n_ov = 0
            n_30 = 0
            for pi, pb in enumerate(props):
                if row[pi] >= 0.05 or point_in_box(box_center(pb), gb):
                    n_ov += 1
                if row[pi] >= IOU_MATCH_THR:
                    n_30 += 1
            if n_ov > 0:
                split_counts_overlap.append(n_ov)
            if n_30 > 0:
                split_counts_iou30.append(n_30)

    # Proposal-centric metrics (K2b + downstream matched pairs)
    # Plus failure-mode breakdown for missed GT boxes (best_iou < 0.30)
    missed_zero_overlap = 0
    missed_merged = 0
    missed_partial = 0
    for rec, props in zip(records, proposals_by_img):
        gt_tuples = [(b.x1, b.y1, b.x2, b.y2) for b in rec.gt_boxes]
        for gb in gt_tuples:
            ious = [box_iou(gb, pb) for pb in props]
            best_i = max(ious) if ious else 0.0
            if best_i >= IOU_MATCH_THR:
                continue
            if best_i == 0.0:
                missed_zero_overlap += 1
            else:
                best_pb = props[int(np.argmax(ious))]
                gt_area = max(1, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                pb_area = max(1, (best_pb[2] - best_pb[0]) * (best_pb[3] - best_pb[1]))
                if pb_area > 2.0 * gt_area:
                    missed_merged += 1
                else:
                    missed_partial += 1

    for rec, props in zip(records, proposals_by_img):
        gt_tuples = [(b.x1, b.y1, b.x2, b.y2) for b in rec.gt_boxes]
        n_g = len(gt_tuples)
        n_p = len(props)
        if n_p == 0:
            continue
        iou_mat = np.zeros((n_g, n_p), dtype=np.float64)
        for gi, gb in enumerate(gt_tuples):
            for pi, pb in enumerate(props):
                iou_mat[gi, pi] = box_iou(gb, pb)
        for pi, pb in enumerate(props):
            col = iou_mat[:, pi]
            best_gi = int(np.argmax(col))
            best_i = float(col[best_gi])
            if best_i < IOU_MATCH_THR:
                prop_unmatched_30 += 1
            else:
                matched_pairs.append(
                    {
                        "img_idx": rec.idx,
                        "group_id": rec.group_id,
                        "filename": rec.filename,
                        "prop_box": pb,
                        "gt_idx": best_gi,
                        "gt_label": rec.gt_boxes[best_gi].label,
                        "iou": best_i,
                    }
                )
            if best_i < IOU_NOISE_THR:
                prop_unmatched_10 += 1

    recall_30 = gt_hit_30 / total_gt if total_gt else 0.0
    recall_50 = gt_hit_50 / total_gt if total_gt else 0.0
    center_recall = gt_center_hit / total_gt if total_gt else 0.0
    mean_split_ov = float(np.mean(split_counts_overlap)) if split_counts_overlap else 0.0
    mean_split_30 = float(np.mean(split_counts_iou30)) if split_counts_iou30 else 0.0
    fp_rate_30 = prop_unmatched_30 / total_props if total_props else 0.0
    fp_rate_10 = prop_unmatched_10 / total_props if total_props else 0.0

    return {
        "name": label,
        "total_images": len(records),
        "total_gt_boxes": total_gt,
        "total_proposals": total_props,
        "proposals_per_image": round(total_props / len(records), 3),
        "gt_recall_iou30": recall_30,
        "gt_hit_iou30": gt_hit_30,
        "gt_recall_iou50": recall_50,
        "gt_hit_iou50": gt_hit_50,
        "gt_center_hit_rate": center_recall,
        "mean_best_iou": float(np.mean(best_ious)),
        "median_best_iou": float(np.median(best_ious)),
        "single_box_recall_iou30": single_hit_30 / single_gt if single_gt else 0.0,
        "single_box_counts": [single_hit_30, single_gt],
        "multi_box_recall_iou30": multi_hit_30 / multi_gt if multi_gt else 0.0,
        "multi_box_counts": [multi_hit_30, multi_gt],
        "crop_gt_recall_iou30": crop_hit_30 / crop_gt if crop_gt else 0.0,
        "crop_gt_counts": [crop_hit_30, crop_gt],
        "weed_gt_recall_iou30": weed_hit_30 / weed_gt if weed_gt else 0.0,
        "weed_gt_counts": [weed_hit_30, weed_gt],
        "k2a_mean_overlapping_contours_per_hit_gt": mean_split_ov,
        "k2a_mean_iou30_contours_per_hit_gt": mean_split_30,
        "k2b_fp_proposal_rate_iou30": fp_rate_30,
        "k2b_fp_proposal_count_iou30": prop_unmatched_30,
        "k2b_fp_proposal_rate_iou10": fp_rate_10,
        "k2b_fp_proposal_count_iou10": prop_unmatched_10,
        "missed_gt_breakdown": {
            "total_missed": total_gt - gt_hit_30,
            "zero_overlap_deleted_or_no_mask": missed_zero_overlap,
            "merged_into_larger_contour": missed_merged,
            "partial_or_fragmented": missed_partial,
        },
        "matched_pairs": matched_pairs,
    }


def summarize_oof_predictions(
    y_true: np.ndarray,
    proba: np.ndarray,
    green_ratios: np.ndarray,
    threshold: float = CONFIDENCE_THRESHOLD,
    min_green_ratio: float = MIN_GREEN_RATIO,
) -> dict:
    """
    Summarize OOF predictions with strict abstention & safety-gate transparency:
      - Raw metrics (argmax over all samples)
      - Safety-gated metrics (@ threshold=0.65 and green_ratio >= 0.03)
      - Exact class breakdown of all `unknown` and `empty` abstentions
      - CropFP rate (true crop predicted confident weed -> sprayed)
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    proba = np.asarray(proba, dtype=np.float64)
    gr = np.asarray(green_ratios, dtype=np.float64)

    y_pred = np.argmax(proba, axis=1)
    max_conf = np.max(proba, axis=1)

    empty_mask = gr < min_green_ratio
    unk_mask = (~empty_mask) & (max_conf < threshold)
    conf_mask = (~empty_mask) & (max_conf >= threshold)

    n_total = int(len(y_true))
    n_crop = int(np.sum(y_true == 0))
    n_weed = int(np.sum(y_true == 1))

    n_empty = int(np.sum(empty_mask))
    n_unk = int(np.sum(unk_mask))
    n_conf = int(np.sum(conf_mask))

    crop_fp_conf = int(np.sum(conf_mask & (y_true == 0) & (y_pred == 1)))
    weed_tp_conf = int(np.sum(conf_mask & (y_true == 1) & (y_pred == 1)))
    crop_tp_conf = int(np.sum(conf_mask & (y_true == 0) & (y_pred == 0)))
    weed_fn_as_crop_conf = int(np.sum(conf_mask & (y_true == 1) & (y_pred == 0)))

    # Unknown class distribution (mandatory per methodology protocol)
    unk_crop = int(np.sum(unk_mask & (y_true == 0)))
    unk_weed = int(np.sum(unk_mask & (y_true == 1)))
    empty_crop = int(np.sum(empty_mask & (y_true == 0)))
    empty_weed = int(np.sum(empty_mask & (y_true == 1)))

    # Also compute threshold-only (without green gate) for direct comparison with ADR-05
    unk_thr_only = max_conf < threshold
    conf_thr_only = ~unk_thr_only
    crop_fp_thr_only = int(np.sum(conf_thr_only & (y_true == 0) & (y_pred == 1)))

    return {
        "n_total": n_total,
        "n_crop": n_crop,
        "n_weed": n_weed,
        "raw_acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "crop_recall_raw": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "weed_recall_raw": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "empty_rate": n_empty / n_total if n_total else 0.0,
        "empty_counts": {"total": n_empty, "crop": empty_crop, "weed": empty_weed},
        "unknown_rate": n_unk / n_total if n_total else 0.0,
        "unknown_counts": {"total": n_unk, "crop": unk_crop, "weed": unk_weed},
        "confident_rate": n_conf / n_total if n_total else 0.0,
        "confident_acc": float(accuracy_score(y_true[conf_mask], y_pred[conf_mask])) if n_conf else None,
        "crop_fp_rate": crop_fp_conf / n_crop if n_crop else 0.0,
        "crop_fp_count": crop_fp_conf,
        "crop_fp_rate_thr_only": crop_fp_thr_only / n_crop if n_crop else 0.0,
        "confident_weed_recall": weed_tp_conf / n_weed if n_weed else 0.0,
        "confident_crop_recall": crop_tp_conf / n_crop if n_crop else 0.0,
        "confident_weed_as_crop_count": weed_fn_as_crop_conf,
    }


def evaluate_roi_set_grouped_cv(
    X_whole: np.ndarray,
    y_whole: np.ndarray,
    X_roi: np.ndarray,
    y_roi: np.ndarray,
    roi_img_idx: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    prod_model=None,
) -> dict:
    """
    Zero-leakage image-grouped 10x5 CV:
      - In each fold, fit whole-frame V1 RF strictly on train-fold whole frames.
      - Evaluate on all ROIs whose source image belongs to val-fold (strict group isolation).
    Also evaluates fold-level mean±std of Macro-F1 and Accuracy across the 50 folds.
    """
    assert len(X_roi) == len(y_roi) == len(roi_img_idx)
    yt_all, pr_all, gr_all = [], [], []
    fold_f1s, fold_accs, fold_bals, fold_cfps = [], [], [], []

    for tr_idx, va_idx in splits:
        tr_set = set(tr_idx.tolist())
        va_set = set(va_idx.tolist())
        assert tr_set.isdisjoint(va_set), "Leakage guard failed: fold image overlap!"

        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=1,
            class_weight=None,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_whole[tr_idx], y_whole[tr_idx])

        va_mask = np.isin(roi_img_idx, va_idx)
        assert not np.any(np.isin(roi_img_idx[va_mask], tr_idx)), "Group leakage guard failed!"
        if not np.any(va_mask):
            continue

        X_va = X_roi[va_mask]
        y_va = y_roi[va_mask]
        pr_va = clf.predict_proba(X_va)
        pred_va = np.argmax(pr_va, axis=1)
        conf_va = np.max(pr_va, axis=1)
        gr_va = X_va[:, 3]

        fold_accs.append(float(accuracy_score(y_va, pred_va)))
        fold_bals.append(float(balanced_accuracy_score(y_va, pred_va)))
        fold_f1s.append(float(f1_score(y_va, pred_va, average="macro", zero_division=0)))
        n_c = int(np.sum(y_va == 0))
        cfp = int(np.sum((y_va == 0) & (pred_va == 1) & (conf_va >= CONFIDENCE_THRESHOLD) & (gr_va >= MIN_GREEN_RATIO)))
        fold_cfps.append(cfp / n_c if n_c else 0.0)

        yt_all.append(y_va)
        pr_all.append(pr_va)
        gr_all.append(gr_va)

    oof_summary = summarize_oof_predictions(
        np.concatenate(yt_all),
        np.concatenate(pr_all),
        np.concatenate(gr_all),
    )
    oof_summary["fold_macro_f1_mean"] = float(np.mean(fold_f1s))
    oof_summary["fold_macro_f1_std"] = float(np.std(fold_f1s))
    oof_summary["fold_acc_mean"] = float(np.mean(fold_accs))
    oof_summary["fold_acc_std"] = float(np.std(fold_accs))
    oof_summary["fold_bal_acc_mean"] = float(np.mean(fold_bals))
    oof_summary["fold_crop_fp_mean"] = float(np.mean(fold_cfps))

    out = {"oof": oof_summary}
    if prod_model is not None and len(X_roi) > 0:
        prod_pr = prod_model.predict_proba(X_roi)
        out["prod_model_insample_info_only"] = summarize_oof_predictions(
            y_roi,
            prod_pr,
            X_roi[:, 3],
        )
    return out


def compute_feature_shift(X_whole: np.ndarray, X_roi: np.ndarray) -> dict:
    """Compare 9-feature distributions between whole frames and ROI crops (SMD + KS)."""
    rows = []
    ks_vals = []
    abs_smd_vals = []
    for i, name in enumerate(FEATURE_NAMES):
        w_v = X_whole[:, i]
        r_v = X_roi[:, i]
        w_mean, w_std, w_med = float(np.mean(w_v)), float(np.std(w_v)), float(np.median(w_v))
        r_mean, r_std, r_med = float(np.mean(r_v)), float(np.std(r_v)), float(np.median(r_v))
        pooled = float(np.sqrt(0.5 * (w_std**2 + r_std**2)))
        smd = (r_mean - w_mean) / pooled if pooled > 1e-12 else 0.0
        ks_stat, ks_p = ks_2samp(w_v, r_v)
        ks_vals.append(float(ks_stat))
        abs_smd_vals.append(abs(float(smd)))
        rows.append(
            {
                "feature": name,
                "whole_mean": w_mean,
                "whole_std": w_std,
                "whole_median": w_med,
                "roi_mean": r_mean,
                "roi_std": r_std,
                "roi_median": r_med,
                "smd": float(smd),
                "ks_stat": float(ks_stat),
                "ks_p": float(ks_p),
            }
        )
    return {
        "mean_ks_stat": float(np.mean(ks_vals)),
        "mean_abs_smd": float(np.mean(abs_smd_vals)),
        "per_feature": rows,
    }


def build_grid_3x3_baseline(
    records: list[ImageRecord],
    imgs: list[np.ndarray],
) -> tuple[list[list[tuple[int, int, int, int]]], np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Baseline B: Fixed 3x3 grid over each image.
    Active cells are those with green_ratio >= MIN_GREEN_RATIO.
    Returns:
      - active_boxes_by_img (for localization comparison against Multi-ROI)
      - X_grid, y_grid, grid_img_idx (for GT-overlapping active cells -> classification comparison)
      - extra localization summary (GT center falling in an active cell)
    """
    active_boxes_by_img: list[list[tuple[int, int, int, int]]] = []
    X_cells: list[list[float]] = []
    y_cells: list[int] = []
    img_idxs: list[int] = []

    total_cells = 0
    active_cells = 0
    gt_center_in_active_cell = 0
    total_gt = 0
    active_without_gt = 0

    for rec, img in zip(records, imgs):
        h, w = img.shape[:2]
        gt_tuples = [(b.x1, b.y1, b.x2, b.y2) for b in rec.gt_boxes]
        total_gt += len(gt_tuples)

        img_active: list[tuple[int, int, int, int]] = []
        for r in range(3):
            y1 = int(round(r * h / 3.0))
            y2 = int(round((r + 1) * h / 3.0))
            for c in range(3):
                x1 = int(round(c * w / 3.0))
                x2 = int(round((c + 1) * w / 3.0))
                total_cells += 1
                tile = img[y1:y2, x1:x2]
                feat = extract_features_from_array(tile)
                if feat[3] < MIN_GREEN_RATIO:
                    continue
                active_cells += 1
                cell_box = (x1, y1, x2, y2)
                img_active.append(cell_box)

                # Assign GT label if cell overlaps any GT box (best IoU > 0)
                ious = [box_iou(cell_box, gb) for gb in gt_tuples]
                best_gi = int(np.argmax(ious))
                if ious[best_gi] > 0.0:
                    X_cells.append(feat)
                    y_cells.append(rec.gt_boxes[best_gi].label)
                    img_idxs.append(rec.idx)
                else:
                    active_without_gt += 1

        active_boxes_by_img.append(img_active)
        for gb in gt_tuples:
            gc = box_center(gb)
            if any(point_in_box(gc, cb) for cb in img_active):
                gt_center_in_active_cell += 1

    extra = {
        "total_grid_cells": total_cells,
        "active_cells_ge_3pct_green": active_cells,
        "active_cells_per_image": active_cells / len(records),
        "active_cells_zero_gt_overlap": active_without_gt,
        "active_cells_zero_gt_overlap_rate": active_without_gt / active_cells if active_cells else 0.0,
        "gt_center_covered_by_active_cell_rate": gt_center_in_active_cell / total_gt if total_gt else 0.0,
        "gt_center_covered_counts": [gt_center_in_active_cell, total_gt],
    }
    return (
        active_boxes_by_img,
        np.array(X_cells, dtype=np.float64),
        np.array(y_cells, dtype=np.int64),
        np.array(img_idxs, dtype=np.int64),
        extra,
    )


def evaluate_mixed_case_study(
    mixed_rec: ImageRecord,
    mixed_img: np.ndarray,
    proposals: list[tuple[int, int, int, int]],
    X_whole: np.ndarray,
    y_whole: np.ndarray,
    best_pad: float,
    seed: int,
) -> dict:
    """
    Evaluate the sole mixed-class train image (agri_0_1852.jpeg: 13 crop + 1 weed)
    using a leave-one-image-out whole-frame V1 RF (strictly excluding agri_0_1852).
    """
    keep_mask = np.arange(len(y_whole)) != mixed_rec.idx
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=1,
        class_weight=None,
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(X_whole[keep_mask], y_whole[keep_mask])

    gt_details = []
    for gi, b in enumerate(mixed_rec.gt_boxes):
        gb = (b.x1, b.y1, b.x2, b.y2)
        best_iou = max((box_iou(gb, pb) for pb in proposals), default=0.0)
        roi = crop_square_roi(mixed_img, gb, best_pad)
        feat = np.array(extract_features_from_array(roi), dtype=np.float64)
        pr = clf.predict_proba(feat.reshape(1, -1))[0]
        raw_pred = CLASS_NAMES[int(np.argmax(pr))]
        conf = float(np.max(pr))
        if feat[3] < MIN_GREEN_RATIO:
            gated = "empty"
        elif conf < CONFIDENCE_THRESHOLD:
            gated = "unknown"
        else:
            gated = raw_pred
        gt_details.append(
            {
                "gt_idx": gi,
                "true_label": CLASS_NAMES[b.label],
                "box": [b.x1, b.y1, b.x2, b.y2],
                "best_proposal_iou": round(best_iou, 3),
                "caught_iou30": best_iou >= IOU_MATCH_THR,
                "roi_green_ratio": round(float(feat[3]), 4),
                "raw_pred": raw_pred,
                "confidence": round(conf, 4),
                "gated_pred": gated,
            }
        )

    return {
        "filename": mixed_rec.filename,
        "n_gt_crop": sum(1 for b in mixed_rec.gt_boxes if b.label == 0),
        "n_gt_weed": sum(1 for b in mixed_rec.gt_boxes if b.label == 1),
        "n_proposals": len(proposals),
        "padding_used": best_pad,
        "gt_boxes": gt_details,
    }


def render_markdown(payload: dict) -> str:
    ds = payload["dataset"]
    k1_multi = payload["proposals"]["multi_contour"]
    k1_single = payload["proposals"]["single_largest_contour"]
    k1_grid = payload["proposals"]["grid_3x3_active"]
    whole_oof = payload["classification"]["whole_frame_ref"]["oof"]
    best_p = payload["best_padding_by_gt_f1"]
    best_gt_oof = payload["classification"]["gt_rois"][f"p={best_p:.2f}"]["oof"]
    best_prop_oof = payload["classification"]["matched_proposal_rois"][f"p={best_p:.2f}"]["oof"]
    grid_oof = payload["classification"]["grid_3x3_baseline"]["oof"]
    gates = payload["go_no_go"]

    lines = [
        "# Stage 1 Report — Non-Deep-Learning Multi-ROI + V1 Diagnostics",
        "",
        "> **Strict Isolation Guarantee:** Evaluated solely on `dataset_clean/train` (`n = 224` images, `391` YOLO GT boxes). "
        "The `57`-image holdout test split was **never loaded or inspected**. Production models, `FloraScan` code, `main` branch, "
        "and `DECISIONS.md` remain completely untouched.",
        "",
        "## 0. Audit & Parity Guards",
        "",
        f"- **V1 Parity Guard (`robustness_common` vs `FloraScan/backend/services/cv_service.py`):** PASS (`max_abs_diff = {payload['parity_max_abs_diff']:.2e}`)",
        f"- **Train Split Audit:** `{ds['n_images']}` images (`{ds['n_crop_images']} crop`, `{ds['n_weed_images']} weed`), `{ds['n_gt_boxes']}` total GT boxes (`{ds['n_gt_crop']} crop`, `{ds['n_gt_weed']} weed`)",
        f"- **Multi-Box & Corrected Images in Train:** `{ds['n_multi_box_images']}` multi-box images (`{ds['n_multi_box_gt']}` GT boxes), `{ds['n_corrected_images']}` label-corrected images (single-class GT boxes synced to `manifest.final_label`), `{ds['n_mixed_class_images']}` mixed-class image (`agri_0_1852.jpeg`)",
        f"- **CV Protocol:** `10×5` Repeated Stratified **Image-Grouped** CV (`50` folds; all ROIs from the same source image strictly stay in the same fold — zero ROI leakage).",
        "",
        "---",
        "",
        "## 1. Pre-Registered Stage 1 Go / No-Go Summary",
        "",
        "| Gate | Metric (224-Train Only) | Pre-Registered Threshold | Measured (Stage 1) | Stage 1 Status |",
        "| :---: | :--- | :--- | :--- | :---: |",
        f"| **K1** | Multi-Contour GT Recall (`IoU ≥ 0.30`) | `≥ 75.0%` | **`{k1_multi['gt_recall_iou30']*100:.2f}%`** (`{k1_multi['gt_hit_iou30']}/{k1_multi['total_gt_boxes']}`) | **{'PASS' if gates['K1_pass'] else 'NO-GO'}** |",
        f"| **K2a** | Mean Overlapping Contours per Hit GT | `≤ 2.00` | **`{k1_multi['k2a_mean_overlapping_contours_per_hit_gt']:.2f}`** (`IoU≥0.30`: `{k1_multi['k2a_mean_iou30_contours_per_hit_gt']:.2f}`) | **{'PASS' if gates['K2a_pass'] else 'NO-GO'}** |",
        f"| **K2b** | Unmatched Proposal Rate (`IoU < 0.30`) | `≤ 50.0%` | **`{k1_multi['k2b_fp_proposal_rate_iou30']*100:.2f}%`** (`IoU<0.10` noise: `{k1_multi['k2b_fp_proposal_rate_iou10']*100:.2f}%`) | **{'PASS' if gates['K2b_pass'] else 'NO-GO'}** |",
        f"| **K3 (Stage 1)** | GT ROI Macro-F1 vs Whole-Frame V1 (`p={best_p:.2f}`) | Drop `≤ 8.0 pp` (if exceeded → Stage 2 retrain needed) | **`{best_gt_oof['fold_macro_f1_mean']*100:.2f}%`** vs `{whole_oof['fold_macro_f1_mean']*100:.2f}%` (`{(best_gt_oof['fold_macro_f1_mean']-whole_oof['fold_macro_f1_mean'])*100:+.2f} pp`) | **{'PASS (No Retrain Needed)' if gates['K3_stage1_pass'] else 'SHIFT DETECTED (Stage 2 Needed)'}** |",
        f"| **K4 (Stage 1)** | GT ROI `CropFP` `@ 0.65` (`p={best_p:.2f}`) | `≤ 2.00%` (if exceeded → Stage 2 retrain needed) | **`{best_gt_oof['crop_fp_rate']*100:.2f}%`** (`{best_gt_oof['crop_fp_count']}/{best_gt_oof['n_crop']}` OOF crops) | **{'PASS' if gates['K4_stage1_pass'] else 'FAIL (Stage 2 Needed)'}** |",
        "",
        f"> **Stage 1 Verdict:** `{gates['stage1_verdict']}` — {gates['stage1_rationale']}",
        "",
        "---",
        "",
        "## 2. Region Proposal Quality (K1 / K2): Multi-Contour vs Single-Contour vs 3×3 Grid",
        "",
        "| Proposer | Proposals (avg/img) | GT Recall `IoU≥0.30` | GT Recall `IoU≥0.50` | Single-Box Rec | Multi-Box Rec | Crop / Weed Rec (`0.30`) | Mean Split (`ov / 0.30`) | Unmatched Props (`<0.30` / `<0.10`) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]

    for p_res in (k1_single, k1_multi, k1_grid):
        lines.append(
            f"| **{p_res['name']}** | `{p_res['total_proposals']}` (`{p_res['proposals_per_image']:.2f}`) | "
            f"**{p_res['gt_recall_iou30']*100:.2f}%** (`{p_res['gt_hit_iou30']}/{p_res['total_gt_boxes']}`) | "
            f"{p_res['gt_recall_iou50']*100:.2f}% | "
            f"{p_res['single_box_recall_iou30']*100:.1f}% (`{p_res['single_box_counts'][0]}/{p_res['single_box_counts'][1]}`) | "
            f"{p_res['multi_box_recall_iou30']*100:.1f}% (`{p_res['multi_box_counts'][0]}/{p_res['multi_box_counts'][1]}`) | "
            f"{p_res['crop_gt_recall_iou30']*100:.1f}% / {p_res['weed_gt_recall_iou30']*100:.1f}% | "
            f"{p_res['k2a_mean_overlapping_contours_per_hit_gt']:.2f} / {p_res['k2a_mean_iou30_contours_per_hit_gt']:.2f} | "
            f"{p_res['k2b_fp_proposal_rate_iou30']*100:.1f}% / {p_res['k2b_fp_proposal_rate_iou10']*100:.1f}% |"
        )

    g_ex = payload["grid_3x3_extra"]
    mb = k1_multi["missed_gt_breakdown"]
    lines.extend([
        "",
        f"- **Why Multi-Contour Missed `{mb['total_missed']}` GT Boxes (`IoU < 0.30`):** "
        f"`{mb['zero_overlap_deleted_or_no_mask']}` zero-overlap (small/faint plants deleted by `MORPH_OPEN` or `min_area=0.3%`), "
        f"`{mb['merged_into_larger_contour']}` merged into a `>2×` larger contour (touching plants / `MORPH_CLOSE` fusion), "
        f"`{mb['partial_or_fragmented']}` partial/fragmented (`0 < IoU < 0.30`).",
        f"- **3×3 Grid Coverage Note:** Active cells (`green_ratio ≥ 3%`) = `{g_ex['active_cells_ge_3pct_green']}/{g_ex['total_grid_cells']}` "
        f"(`{g_ex['active_cells_per_image']:.2f}`/img); GT centers falling inside an active cell = **`{g_ex['gt_center_covered_by_active_cell_rate']*100:.2f}%`** "
        f"(`{g_ex['gt_center_covered_counts'][0]}/{g_ex['gt_center_covered_counts'][1]}`), but `{g_ex['active_cells_zero_gt_overlap_rate']*100:.1f}%` of active tiles have **zero overlap** with any GT box.",
        "",
        "---",
        "",
        "## 3. Classification on Cropped ROIs Using Current Whole-Frame V1 RF (Zero-Leakage 10×5 Image-Grouped OOF)",
        "",
        "> Every fold trains `V1 RF` strictly on whole training-fold frames (`~179` imgs) and evaluates on validation-fold ROIs (`0` image overlap). "
        "Threshold = `0.65`, green gate = `3%`. `Unknown` class breakdown (`crop / weed`) is reported explicitly.",
        "",
        "| Eval Set | OOF Macro-F1 (Fold Mean±SD) | Δ F1 vs Whole | OOF Raw Acc | OOF Bal Acc | `CropFP` `@0.65` | Conf Weed Rec | `Unknown` Rate (`C / W`) | `Empty` (`<3%`) | Prod Model In-Sample F1 *(info only)* |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ])

    def _fmt_row(title: str, entry: dict, ref_f1: float) -> str:
        o = entry["oof"]
        delta_pp = (o["fold_macro_f1_mean"] - ref_f1) * 100.0
        delta_s = "REF" if title.startswith("Whole-Frame") else f"{delta_pp:+.2f} pp"
        ins = entry.get("prod_model_insample_info_only")
        ins_s = f"{ins['macro_f1']*100:.2f}%" if ins else "—"
        uc = o["unknown_counts"]
        return (
            f"| **{title}** | **{o['fold_macro_f1_mean']*100:.2f}%** ± {o['fold_macro_f1_std']*100:.2f}% | "
            f"{delta_s} | {o['raw_acc']*100:.2f}% | {o['balanced_acc']*100:.2f}% | "
            f"**{o['crop_fp_rate']*100:.2f}%** | {o['confident_weed_recall']*100:.1f}% | "
            f"{o['unknown_rate']*100:.1f}% (`{uc['crop']}` / `{uc['weed']}`) | "
            f"{o['empty_rate']*100:.1f}% | {ins_s} |"
        )

    ref_f1 = whole_oof["fold_macro_f1_mean"]
    lines.append(_fmt_row("Whole-Frame V1 (Ref, n=224)", payload["classification"]["whole_frame_ref"], ref_f1))
    for p in PADDINGS:
        key = f"p={p:.2f}"
        lines.append(_fmt_row(f"GT ROIs (`{key}`, n=391)", payload["classification"]["gt_rois"][key], ref_f1))
    for p in PADDINGS:
        key = f"p={p:.2f}"
        n_m = payload["classification"]["matched_proposal_rois"][key]["n_unique_rois"]
        lines.append(_fmt_row(f"OpenCV Matched ROIs (`{key}`, n={n_m})", payload["classification"]["matched_proposal_rois"][key], ref_f1))
    lines.append(_fmt_row(f"Baseline B: 3×3 Grid Active Tiles (n={payload['classification']['grid_3x3_baseline']['n_unique_rois']})", payload["classification"]["grid_3x3_baseline"], ref_f1))

    lines.extend([
        "",
        "---",
        "",
        "## 4. Feature-Shift Diagnostics (Whole Frame vs Padded GT ROIs)",
        "",
        "| Padding | Mean 9-Feature KS Stat ↓ | Mean \\|SMD\\| ↓ | `green_ratio` Med (Whole → ROI) | `area` Med (Whole → ROI) | `contour_count` Med (Whole → ROI) | `contrast` Med (Whole → ROI) | `hog_mean` Med (Whole → ROI) |",
        "| :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for p in PADDINGS:
        key = f"p={p:.2f}"
        fs = payload["feature_shift"][key]
        pf = {row["feature"]: row for row in fs["per_feature"]}
        lines.append(
            f"| **`{key}`** | **`{fs['mean_ks_stat']:.3f}`** | `{fs['mean_abs_smd']:.3f}` | "
            f"`{pf['green_ratio']['whole_median']:.3f}` → `{pf['green_ratio']['roi_median']:.3f}` | "
            f"`{pf['area']['whole_median']:.0f}` → `{pf['area']['roi_median']:.0f}` | "
            f"`{pf['contour_count']['whole_median']:.1f}` → `{pf['contour_count']['roi_median']:.1f}` | "
            f"`{pf['contrast']['whole_median']:.1f}` → `{pf['contrast']['roi_median']:.1f}` | "
            f"`{pf['hog_mean']['whole_median']:.3f}` → `{pf['hog_mean']['roi_median']:.3f}` |"
        )

    # Full 9-feature breakdown for minimum-KS padding
    min_ks_p = payload["min_shift_padding"]
    fs_best = payload["feature_shift"][f"p={min_ks_p:.2f}"]
    lines.extend([
        "",
        f"### 4b. Detailed 9-Feature Shift at Lowest-Shift Padding (`p={min_ks_p:.2f}`)",
        "",
        "| Feature | Whole Mean ± SD | ROI Mean ± SD | Whole Median | ROI Median | SMD | KS Stat | KS p-value |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in fs_best["per_feature"]:
        lines.append(
            f"| `{row['feature']}` | {row['whole_mean']:.3f} ± {row['whole_std']:.3f} | "
            f"{row['roi_mean']:.3f} ± {row['roi_std']:.3f} | {row['whole_median']:.3f} | "
            f"{row['roi_median']:.3f} | {row['smd']:+.3f} | `{row['ks_stat']:.3f}` | `{row['ks_p']:.2e}` |"
        )

    # Case study: agri_0_1852.jpeg
    cs = payload["mixed_case_study"]
    caught_crop = sum(1 for g in cs["gt_boxes"] if g["true_label"] == "crop" and g["caught_iou30"])
    caught_weed = sum(1 for g in cs["gt_boxes"] if g["true_label"] == "weed" and g["caught_iou30"])
    weed_boxes = [g for g in cs["gt_boxes"] if g["true_label"] == "weed"]
    crop_boxes = [g for g in cs["gt_boxes"] if g["true_label"] == "crop"]
    crop_gated_weed = sum(1 for g in crop_boxes if g["gated_pred"] == "weed")
    crop_gated_crop = sum(1 for g in crop_boxes if g["gated_pred"] == "crop")
    crop_gated_unk = sum(1 for g in crop_boxes if g["gated_pred"] == "unknown")
    crop_gated_emp = sum(1 for g in crop_boxes if g["gated_pred"] == "empty")

    lines.extend([
        "",
        f"---",
        "",
        f"## 5. Mixed-Class Train Case Study (`{cs['filename']}` — Leave-One-Image-Out V1, `p={cs['padding_used']:.2f}`)",
        "",
        f"- **Ground Truth:** `{cs['n_gt_crop']}` crop boxes + `{cs['n_gt_weed']}` weed box (`14` total); OpenCV produced `{cs['n_proposals']}` contours.",
        f"- **Proposal Recall (`IoU ≥ 0.30`):** Crop `{caught_crop}/{cs['n_gt_crop']}`, Weed `{caught_weed}/{cs['n_gt_weed']}`.",
        f"- **GT Crop ROIs (`n={cs['n_gt_crop']}`):** `crop={crop_gated_crop}`, `weed(FP)={crop_gated_weed}`, `unknown={crop_gated_unk}`, `empty={crop_gated_emp}`.",
    ])
    for wb in weed_boxes:
        lines.append(
            f"- **Sole GT Weed ROI (`gt#{wb['gt_idx']}`):** best_proposal_IoU=`{wb['best_proposal_iou']}` "
            f"(`{'CAUGHT' if wb['caught_iou30'] else 'MISSED'}`), green_ratio=`{wb['roi_green_ratio']*100:.2f}%`, "
            f"raw_pred=`{wb['raw_pred']}` (`conf={wb['confidence']:.3f}`) → gated=`{wb['gated_pred']}`."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    workspace_root = repo_root.parent
    parser = argparse.ArgumentParser(description="Stage 1 Multi-ROI + V1 diagnostic evaluation (224-train only).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--reports-dir", type=Path, default=repo_root / "reports")
    args = parser.parse_args()

    print("[INFO] Loading 224 dataset_clean/train images and YOLO GT boxes (test split strictly excluded)...")
    records = load_train_records(repo_root)
    imgs = [cv.imread(str(r.path)) for r in records]
    assert all(im is not None for im in imgs)

    # Mandatory V1 parity guard vs FloraScan/backend/services/cv_service.py (on first 30 train images)
    parity_diff = verify_cv_service_parity([r.path for r in records[:30]], workspace_root / "FloraScan")
    print(f"[PASS] V1 parity guard passed on 30 train images: max_abs_diff={parity_diff:.2e}")

    # Load production model ONLY for informational comparison (never used for Go/No-Go)
    prod_model_path = workspace_root / "FloraScan" / "flora_model.joblib"
    prod_model = joblib.load(prod_model_path) if prod_model_path.is_file() else None

    # 1) Whole-frame V1 features
    print("[INFO] Extracting whole-frame V1 features for 224 train images...")
    X_whole = np.array([extract_features_from_array(im) for im in imgs], dtype=np.float64)
    y_whole = np.array([r.image_label for r in records], dtype=np.int64)
    whole_img_idx = np.arange(len(records), dtype=np.int64)

    # 2) Region proposals: Multi-contour vs Single largest-contour vs 3x3 grid
    print("[INFO] Running OpenCV multi-contour proposer (robot_edge.py mask/morph) on 224 train images...")
    multi_props = [propose_contours_robot_edge(im) for im in imgs]
    single_props = [[p[0]] if p else [] for p in multi_props]

    print("[INFO] Running Baseline B (fixed 3x3 grid, green_ratio >= 3%)...")
    grid_active_boxes, X_grid, y_grid, grid_img_idx, grid_extra = build_grid_3x3_baseline(records, imgs)

    res_multi = evaluate_proposals(records, multi_props, "Multi-Contour (All Significant)")
    res_single = evaluate_proposals(records, single_props, "Single Largest Contour (Current robot_edge)")
    res_grid = evaluate_proposals(records, grid_active_boxes, "Baseline B: 3×3 Grid (Active ≥3% Green)")

    print(
        f"  [K1/K2 Multi-Contour] Recall@0.30={res_multi['gt_recall_iou30']*100:.2f}% "
        f"({res_multi['gt_hit_iou30']}/{res_multi['total_gt_boxes']}), "
        f"Multi-Box Rec={res_multi['multi_box_recall_iou30']*100:.1f}%, "
        f"Split(ov)={res_multi['k2a_mean_overlapping_contours_per_hit_gt']:.2f}, "
        f"FP_prop(<0.30)={res_multi['k2b_fp_proposal_rate_iou30']*100:.1f}% "
        f"(<0.10={res_multi['k2b_fp_proposal_rate_iou10']*100:.1f}%)"
    )

    # 3) Image-grouped 10x5 CV splits (identical seed & scheme to ADR-05)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    splits = list(rskf.split(np.zeros(len(y_whole)), y_whole))

    print(f"[INFO] Running {args.repeats}x5 image-grouped CV (whole-frame reference)...")
    whole_cv = evaluate_roi_set_grouped_cv(
        X_whole, y_whole, X_whole, y_whole, whole_img_idx, splits, args.seed, prod_model=prod_model
    )
    ref_f1 = whole_cv["oof"]["fold_macro_f1_mean"]
    print(
        f"  [Whole-Frame Ref] Acc={whole_cv['oof']['fold_acc_mean']*100:.2f}%, "
        f"Macro-F1={ref_f1*100:.2f}% ± {whole_cv['oof']['fold_macro_f1_std']*100:.2f}%, "
        f"CropFP@0.65={whole_cv['oof']['crop_fp_rate']*100:.2f}%"
    )

    # 4) GT ROI & Matched Proposal ROI evaluation across paddings + feature shift
    gt_roi_results: dict[str, dict] = {}
    prop_roi_results: dict[str, dict] = {}
    feature_shift: dict[str, dict] = {}

    matched_pairs = res_multi["matched_pairs"]

    for pad in PADDINGS:
        key = f"p={pad:.2f}"
        print(f"[INFO] Extracting & evaluating GT ROIs + matched OpenCV ROIs at {key}...")
        X_gt_list, y_gt_list, idx_gt_list = [], [], []
        for rec, img in zip(records, imgs):
            for b in rec.gt_boxes:
                roi = crop_square_roi(img, (b.x1, b.y1, b.x2, b.y2), pad)
                X_gt_list.append(extract_features_from_array(roi))
                y_gt_list.append(b.label)
                idx_gt_list.append(rec.idx)
        X_gt = np.array(X_gt_list, dtype=np.float64)
        y_gt = np.array(y_gt_list, dtype=np.int64)
        idx_gt = np.array(idx_gt_list, dtype=np.int64)

        gt_ev = evaluate_roi_set_grouped_cv(
            X_whole, y_whole, X_gt, y_gt, idx_gt, splits, args.seed, prod_model=prod_model
        )
        gt_ev["n_unique_rois"] = int(len(y_gt))
        gt_roi_results[key] = gt_ev
        feature_shift[key] = compute_feature_shift(X_whole, X_gt)

        # Matched OpenCV proposals
        X_mp_list, y_mp_list, idx_mp_list = [], [], []
        for mp in matched_pairs:
            roi = crop_square_roi(imgs[mp["img_idx"]], mp["prop_box"], pad)
            X_mp_list.append(extract_features_from_array(roi))
            y_mp_list.append(mp["gt_label"])
            idx_mp_list.append(mp["img_idx"])
        X_mp = np.array(X_mp_list, dtype=np.float64)
        y_mp = np.array(y_mp_list, dtype=np.int64)
        idx_mp = np.array(idx_mp_list, dtype=np.int64)

        mp_ev = evaluate_roi_set_grouped_cv(
            X_whole, y_whole, X_mp, y_mp, idx_mp, splits, args.seed, prod_model=prod_model
        )
        mp_ev["n_unique_rois"] = int(len(y_mp))
        prop_roi_results[key] = mp_ev

        go = gt_ev["oof"]
        po = mp_ev["oof"]
        print(
            f"  [{key}] GT-ROI F1={go['fold_macro_f1_mean']*100:.2f}% (Δ={(go['fold_macro_f1_mean']-ref_f1)*100:+.2f}pp), "
            f"CropFP={go['crop_fp_rate']*100:.2f}%, KS={feature_shift[key]['mean_ks_stat']:.3f} | "
            f"OpenCV-ROI F1={po['fold_macro_f1_mean']*100:.2f}%, CropFP={po['crop_fp_rate']*100:.2f}%"
        )

    # 5) Baseline B (3x3 Grid) classification evaluation
    print("[INFO] Evaluating Baseline B (3x3 active grid tiles) with 10x5 image-grouped CV...")
    grid_ev = evaluate_roi_set_grouped_cv(
        X_whole, y_whole, X_grid, y_grid, grid_img_idx, splits, args.seed, prod_model=prod_model
    )
    grid_ev["n_unique_rois"] = int(len(y_grid))
    print(
        f"  [3x3 Grid] F1={grid_ev['oof']['fold_macro_f1_mean']*100:.2f}%, "
        f"CropFP={grid_ev['oof']['crop_fp_rate']*100:.2f}%"
    )

    # Pick best padding by GT ROI OOF Macro-F1 and lowest KS shift
    best_pad = max(PADDINGS, key=lambda p: gt_roi_results[f"p={p:.2f}"]["oof"]["fold_macro_f1_mean"])
    min_shift_pad = min(PADDINGS, key=lambda p: feature_shift[f"p={p:.2f}"]["mean_ks_stat"])

    # 6) Mixed-class case study (agri_0_1852.jpeg)
    mixed_rec = next(r for r in records if r.has_mixed_txt)
    mixed_case = evaluate_mixed_case_study(
        mixed_rec, imgs[mixed_rec.idx], multi_props[mixed_rec.idx], X_whole, y_whole, best_pad, args.seed
    )

    # 7) Pre-registered Go / No-Go evaluation
    best_gt_oof = gt_roi_results[f"p={best_pad:.2f}"]["oof"]
    k1_pass = res_multi["gt_recall_iou30"] >= GATE_K1_MIN_RECALL
    k2a_pass = res_multi["k2a_mean_overlapping_contours_per_hit_gt"] <= GATE_K2A_MAX_SPLIT
    k2b_pass = res_multi["k2b_fp_proposal_rate_iou30"] <= GATE_K2B_MAX_FP_PROP
    k3_stage1_pass = (ref_f1 - best_gt_oof["fold_macro_f1_mean"]) <= GATE_K3_MAX_F1_DROP
    k4_stage1_pass = best_gt_oof["crop_fp_rate"] <= GATE_K4_MAX_CROP_FP

    if not (k1_pass and k2a_pass and k2b_pass):
        verdict = "NO-GO (PROPOSER FAILED K1/K2)"
        rationale = (
            "OpenCV multi-contour region proposer failed pre-registered K1/K2 gates on 224-train; "
            "retraining RF alone cannot fix missing or over-fragmented proposals."
        )
    elif k3_stage1_pass and k4_stage1_pass:
        verdict = "STAGE 1 PASS (NO RETRAIN NEEDED -> READY FOR STAGE 3 FIELD TEST)"
        rationale = (
            f"All K1–K4 Stage 1 gates passed using existing whole-frame V1 RF at p={best_pad:.2f}."
        )
    else:
        verdict = "PROPOSER PASS / CLASSIFIER SHIFT -> STAGE 2 RETRAIN CANDIDATE"
        rationale = (
            f"K1/K2 proposer gates passed, but whole-frame V1 RF exhibits crop-scale shift on ROIs "
            f"(ΔF1={(best_gt_oof['fold_macro_f1_mean']-ref_f1)*100:+.2f} pp, CropFP={best_gt_oof['crop_fp_rate']*100:.2f}%); "
            f"Stage 2 ROI-RF retraining is required before deciding GO vs NO-GO."
        )

    # Strip matched_pairs raw boxes before JSON dump to keep JSON compact
    def _strip_pairs(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "matched_pairs"}

    payload = {
        "parity_max_abs_diff": parity_diff,
        "dataset": {
            "split": "train_only",
            "n_images": len(records),
            "n_crop_images": int(np.sum(y_whole == 0)),
            "n_weed_images": int(np.sum(y_whole == 1)),
            "n_gt_boxes": sum(len(r.gt_boxes) for r in records),
            "n_gt_crop": sum(1 for r in records for b in r.gt_boxes if b.label == 0),
            "n_gt_weed": sum(1 for r in records for b in r.gt_boxes if b.label == 1),
            "n_multi_box_images": sum(1 for r in records if len(r.gt_boxes) > 1),
            "n_multi_box_gt": sum(len(r.gt_boxes) for r in records if len(r.gt_boxes) > 1),
            "n_corrected_images": sum(1 for r in records if r.corrected),
            "n_mixed_class_images": sum(1 for r in records if r.has_mixed_txt),
        },
        "proposals": {
            "single_largest_contour": _strip_pairs(res_single),
            "multi_contour": _strip_pairs(res_multi),
            "grid_3x3_active": _strip_pairs(res_grid),
        },
        "grid_3x3_extra": grid_extra,
        "classification": {
            "whole_frame_ref": whole_cv,
            "gt_rois": gt_roi_results,
            "matched_proposal_rois": prop_roi_results,
            "grid_3x3_baseline": grid_ev,
        },
        "feature_shift": feature_shift,
        "best_padding_by_gt_f1": best_pad,
        "min_shift_padding": min_shift_pad,
        "mixed_case_study": mixed_case,
        "go_no_go": {
            "K1_pass": k1_pass,
            "K2a_pass": k2a_pass,
            "K2b_pass": k2b_pass,
            "K3_stage1_pass": k3_stage1_pass,
            "K4_stage1_pass": k4_stage1_pass,
            "stage1_verdict": verdict,
            "stage1_rationale": rationale,
        },
    }

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.reports_dir / "multi_roi_stage1.json"
    md_path = args.reports_dir / "multi_roi_stage1.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(f"[DONE] Saved Stage 1 report to {md_path} and {json_path}")
    print(f"[VERDICT] {verdict}")


if __name__ == "__main__":
    main()
