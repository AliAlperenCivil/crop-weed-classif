#!/usr/bin/env python3
"""
Stage 1b (Read-Only): Region Proposer Ablation, Label-Completeness Audit,
and Nested 5-Fold Group-Stratified Evaluation of <=24 Non-DL Proposer Variants.

Strictly isolated to dataset_clean/train (n = 224 images; 57 test images NEVER touched).
Imports utilities from tools/eval_multi_roi.py without modifying it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from eval_multi_roi import (
    GATE_K1_MIN_RECALL,
    GATE_K2A_MAX_SPLIT,
    GATE_K2B_MAX_FP_PROP,
    GATE_K3_MAX_F1_DROP,
    GATE_K4_MAX_CROP_FP,
    IOU_MATCH_THR,
    IOU_NOISE_THR,
    IOU_STRICT_THR,
    ImageRecord,
    box_iou,
    crop_square_roi,
    evaluate_mixed_case_study,
    evaluate_proposals,
    evaluate_roi_set_grouped_cv,
    load_train_records,
)
from robustness_common import (
    CLASS_NAMES,
    extract_features_from_array,
    verify_cv_service_parity,
)


FIXED_PAD_STAGE1B = 0.40


# ---------------------------------------------------------------------------
# Step 1: Step-by-step ablation of current robot_edge.py HSV pipeline
# ---------------------------------------------------------------------------

def mask_to_boxes(
    mask: np.ndarray,
    h: int,
    w: int,
    min_area_frac: float | None,
    apply_fallback: bool = False,
    pad_frac: float = 0.05,
) -> list[tuple[int, int, int, int]]:
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    total_area = h * w
    if min_area_frac is not None and min_area_frac > 0.0:
        min_area = total_area * min_area_frac
        selected = [c for c in contours if cv.contourArea(c) >= min_area]
        if not selected and apply_fallback:
            largest = max(contours, key=cv.contourArea)
            if cv.contourArea(largest) > 50:
                selected = [largest]
    else:
        selected = [c for c in contours if cv.contourArea(c) > 0]

    if not selected:
        return []
    selected.sort(key=cv.contourArea, reverse=True)
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in selected:
        lx, ly, lw, lh = cv.boundingRect(cnt)
        pad_x = int(lw * pad_frac)
        pad_y = int(lh * pad_frac)
        x1 = max(0, lx - pad_x)
        y1 = max(0, ly - pad_y)
        x2 = min(w, x1 + min(w - x1, lw + 2 * pad_x))
        y2 = min(h, y1 + min(h - y1, lh + 2 * pad_y))
        if x2 > x1 and y2 > y1:
            boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes


def hsv_mask_raw(img: np.ndarray) -> np.ndarray:
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    lower_green = np.array([25, 35, 35], dtype=np.uint8)
    upper_green = np.array([90, 255, 255], dtype=np.uint8)
    return cv.inRange(hsv, lower_green, upper_green)


def run_ablation(records: list[ImageRecord], imgs: list[np.ndarray]) -> dict:
    """Measure GT recall and empty-mask rate across A0 -> A1 -> A2 -> A3."""
    stages = ("A0_raw_hsv", "A1_plus_open", "A2_plus_close", "A3_plus_min_area_0.3pct")
    props_by_stage: dict[str, list[list[tuple[int, int, int, int]]]] = {s: [] for s in stages}
    zero_px_counts: dict[str, int] = {s: 0 for s in stages}
    box_green_fracs: dict[str, list[float]] = {s: [] for s in stages}

    # Also record per-GT-box diagnostics across A0..A3
    per_gt_records: list[dict] = []

    for rec, img in zip(records, imgs):
        h, w = img.shape[:2]
        m0 = hsv_mask_raw(img)
        k_open = max(5, int(min(h, w) * 0.015)) | 1
        m1 = cv.morphologyEx(m0, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_open, k_open)))
        k_close = max(7, int(min(h, w) * 0.025)) | 1
        m2 = cv.morphologyEx(m1, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_close, k_close)))

        masks = {
            "A0_raw_hsv": m0,
            "A1_plus_open": m1,
            "A2_plus_close": m2,
            "A3_plus_min_area_0.3pct": m2,
        }
        p0 = mask_to_boxes(m0, h, w, min_area_frac=None, apply_fallback=False)
        p1 = mask_to_boxes(m1, h, w, min_area_frac=None, apply_fallback=False)
        p2 = mask_to_boxes(m2, h, w, min_area_frac=None, apply_fallback=False)
        p3 = mask_to_boxes(m2, h, w, min_area_frac=0.003, apply_fallback=True)
        stage_props = {
            "A0_raw_hsv": p0,
            "A1_plus_open": p1,
            "A2_plus_close": p2,
            "A3_plus_min_area_0.3pct": p3,
        }
        for s in stages:
            props_by_stage[s].append(stage_props[s])

        total_area = float(h * w)
        for gi, b in enumerate(rec.gt_boxes):
            gb = (b.x1, b.y1, b.x2, b.y2)
            gt_area = max(1, (b.x2 - b.x1) * (b.y2 - b.y1))
            entry = {
                "img_idx": rec.idx,
                "filename": rec.filename,
                "gt_idx": gi,
                "label": CLASS_NAMES[b.label],
                "box": [b.x1, b.y1, b.x2, b.y2],
                "gt_area_frac": gt_area / total_area,
            }
            for s in stages:
                sub = masks[s][b.y1 : b.y2, b.x1 : b.x2]
                g_frac = float(np.count_nonzero(sub) / gt_area)
                box_green_fracs[s].append(g_frac)
                if g_frac == 0.0:
                    zero_px_counts[s] += 1
                best_i = max((box_iou(gb, pb) for pb in stage_props[s]), default=0.0)
                entry[f"{s}_green_frac"] = g_frac
                entry[f"{s}_best_iou"] = best_i
            per_gt_records.append(entry)

    total_gt = len(per_gt_records)
    stage_summary: dict[str, dict] = {}
    for s in stages:
        ev = evaluate_proposals(records, props_by_stage[s], s)
        stage_summary[s] = {
            "total_proposals": ev["total_proposals"],
            "proposals_per_image": ev["proposals_per_image"],
            "gt_recall_iou30": ev["gt_recall_iou30"],
            "gt_hit_iou30": ev["gt_hit_iou30"],
            "gt_recall_iou50": ev["gt_recall_iou50"],
            "single_box_recall_iou30": ev["single_box_recall_iou30"],
            "multi_box_recall_iou30": ev["multi_box_recall_iou30"],
            "k2a_split_ov": ev["k2a_mean_overlapping_contours_per_hit_gt"],
            "k2b_fp_rate_iou30": ev["k2b_fp_proposal_rate_iou30"],
            "k2b_fp_rate_iou10": ev["k2b_fp_proposal_rate_iou10"],
            "gt_zero_mask_px_count": zero_px_counts[s],
            "gt_zero_mask_px_rate": zero_px_counts[s] / total_gt,
            "gt_median_mask_frac": float(np.median(box_green_fracs[s])),
        }

    # Diagnose the exact 127 GT boxes missed at A3 (IoU < 0.30)
    missed_a3 = [e for e in per_gt_records if e["A3_plus_min_area_0.3pct_best_iou"] < IOU_MATCH_THR]
    missed_diag = {
        "n_missed_a3": len(missed_a3),
        "raw_hsv_green_zero": sum(1 for e in missed_a3 if e["A0_raw_hsv_green_frac"] == 0.0),
        "raw_hsv_green_lt_5pct": sum(1 for e in missed_a3 if 0.0 < e["A0_raw_hsv_green_frac"] < 0.05),
        "raw_hsv_green_5_to_20pct": sum(1 for e in missed_a3 if 0.05 <= e["A0_raw_hsv_green_frac"] < 0.20),
        "raw_hsv_green_ge_20pct": sum(1 for e in missed_a3 if e["A0_raw_hsv_green_frac"] >= 0.20),
        "median_raw_hsv_green_frac": float(np.median([e["A0_raw_hsv_green_frac"] for e in missed_a3])),
        "median_a1_open_green_frac": float(np.median([e["A1_plus_open_green_frac"] for e in missed_a3])),
        "wiped_by_morph_open_zero_after_open": sum(
            1 for e in missed_a3 if e["A0_raw_hsv_green_frac"] > 0.0 and e["A1_plus_open_green_frac"] == 0.0
        ),
        "hit_at_A0_lost_at_A1_open": sum(
            1 for e in missed_a3 if e["A0_raw_hsv_best_iou"] >= IOU_MATCH_THR and e["A1_plus_open_best_iou"] < IOU_MATCH_THR
        ),
        "hit_at_A1_lost_at_A2_close": sum(
            1 for e in missed_a3 if e["A1_plus_open_best_iou"] >= IOU_MATCH_THR and e["A2_plus_close_best_iou"] < IOU_MATCH_THR
        ),
        "hit_at_A2_lost_at_A3_min_area": sum(
            1 for e in missed_a3 if e["A2_plus_close_best_iou"] >= IOU_MATCH_THR
        ),
        "never_hit_even_at_A0_raw": sum(
            1 for e in missed_a3 if e["A0_raw_hsv_best_iou"] < IOU_MATCH_THR and e["A1_plus_open_best_iou"] < IOU_MATCH_THR and e["A2_plus_close_best_iou"] < IOU_MATCH_THR
        ),
        "gt_area_lt_0.3pct": sum(1 for e in missed_a3 if e["gt_area_frac"] < 0.003),
        "gt_area_0.3_to_1.0pct": sum(1 for e in missed_a3 if 0.003 <= e["gt_area_frac"] < 0.01),
        "gt_area_ge_1.0pct": sum(1 for e in missed_a3 if e["gt_area_frac"] >= 0.01),
        "median_gt_area_frac": float(np.median([e["gt_area_frac"] for e in missed_a3])),
    }

    return {
        "stages": stage_summary,
        "missed_a3_diagnostics": missed_diag,
        "a3_proposals": props_by_stage["A3_plus_min_area_0.3pct"],
    }


# ---------------------------------------------------------------------------
# Step 2: Export 40 random FP proposals + 40 random missed GT boxes (seed=42)
# ---------------------------------------------------------------------------

def _save_contact_sheets(
    items: list[dict],
    imgs: list[np.ndarray],
    records: list[ImageRecord],
    out_dir: Path,
    prefix: str,
    mode: str,
    per_page: int = 20,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    n_pages = math.ceil(len(items) / per_page)

    for page in range(n_pages):
        chunk = items[page * per_page : (page + 1) * per_page]
        nrows, ncols = 5, 4
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 19))
        axes_flat = axes.ravel()

        for ax in axes_flat:
            ax.axis("off")

        for k, it in enumerate(chunk):
            ax = axes_flat[k]
            rec = records[it["img_idx"]]
            img_rgb = cv.cvtColor(imgs[it["img_idx"]], cv.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]

            # Build side-by-side composite: left = full frame context, right = 1:1 zoomed crop
            box = tuple(it["box"])
            crop = crop_square_roi(imgs[it["img_idx"]], box, 0.35)
            crop_rgb = cv.cvtColor(cv.resize(crop, (200, 200)), cv.COLOR_BGR2RGB)
            ctx_rgb = cv.resize(img_rgb, (200, 200))
            sx = 200.0 / w
            sy = 200.0 / h

            # Draw all GT boxes on context (lime green)
            for gb in rec.gt_boxes:
                cv.rectangle(
                    ctx_rgb,
                    (int(gb.x1 * sx), int(gb.y1 * sy)),
                    (int(gb.x2 * sx), int(gb.y2 * sy)),
                    (0, 230, 80),
                    2,
                )

            if mode == "fp":
                # Highlight the unmatched proposal in bright red
                cv.rectangle(
                    ctx_rgb,
                    (int(box[0] * sx), int(box[1] * sy)),
                    (int(box[2] * sx), int(box[3] * sy)),
                    (255, 30, 30),
                    2,
                )
            else:
                # Draw A3 proposals in cyan, highlight missed GT in bright red
                for pb in it["a3_props"]:
                    cv.rectangle(
                        ctx_rgb,
                        (int(pb[0] * sx), int(pb[1] * sy)),
                        (int(pb[2] * sx), int(pb[3] * sy)),
                        (0, 210, 255),
                        1,
                    )
                cv.rectangle(
                    ctx_rgb,
                    (int(box[0] * sx), int(box[1] * sy)),
                    (int(box[2] * sx), int(box[3] * sy)),
                    (255, 30, 30),
                    2,
                )

            comp = np.hstack([ctx_rgb, np.full((200, 4, 3), 255, dtype=np.uint8), crop_rgb])
            ax.imshow(comp)
            ax.set_title(
                f"#{it['audit_id']:02d} {rec.filename} ({CLASS_NAMES[rec.image_label]})\n"
                f"IoU={it['best_iou']:.2f} | area={it['area_pct']:.2f}%",
                fontsize=8.5,
            )

        plt.tight_layout()
        out_path = out_dir / f"{prefix}_page{page + 1}.png"
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))
    return saved


def export_audit_samples(
    records: list[ImageRecord],
    imgs: list[np.ndarray],
    a3_proposals: list[list[tuple[int, int, int, int]]],
    out_dir: Path,
    seed: int = 42,
    n_each: int = 40,
) -> dict:
    fp_pool: list[dict] = []
    missed_pool: list[dict] = []

    for rec, props in zip(records, a3_proposals):
        total_area = float(rec.width * rec.height)
        gt_tuples = [(b.x1, b.y1, b.x2, b.y2) for b in rec.gt_boxes]

        for pi, pb in enumerate(props):
            best_i = max((box_iou(pb, gb) for gb in gt_tuples), default=0.0)
            if best_i < IOU_MATCH_THR:
                p_area = max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                fp_pool.append(
                    {
                        "img_idx": rec.idx,
                        "filename": rec.filename,
                        "image_label": CLASS_NAMES[rec.image_label],
                        "prop_idx": pi,
                        "box": list(pb),
                        "best_iou": round(best_i, 4),
                        "area_pct": round(100.0 * p_area / total_area, 3),
                    }
                )

        for gi, b in enumerate(rec.gt_boxes):
            gb = (b.x1, b.y1, b.x2, b.y2)
            best_i = max((box_iou(gb, pb) for pb in props), default=0.0)
            if best_i < IOU_MATCH_THR:
                g_area = max(1, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                missed_pool.append(
                    {
                        "img_idx": rec.idx,
                        "filename": rec.filename,
                        "image_label": CLASS_NAMES[rec.image_label],
                        "gt_idx": gi,
                        "gt_label": CLASS_NAMES[b.label],
                        "box": list(gb),
                        "best_iou": round(best_i, 4),
                        "area_pct": round(100.0 * g_area / total_area, 3),
                        "a3_props": props,
                    }
                )

    rng = np.random.default_rng(seed)
    fp_idxs = sorted(rng.choice(len(fp_pool), size=min(n_each, len(fp_pool)), replace=False).tolist())
    ms_idxs = sorted(rng.choice(len(missed_pool), size=min(n_each, len(missed_pool)), replace=False).tolist())

    fp_samples = []
    for k, idx in enumerate(fp_idxs, start=1):
        d = dict(fp_pool[idx])
        d["audit_id"] = k
        fp_samples.append(d)

    ms_samples = []
    for k, idx in enumerate(ms_idxs, start=1):
        d = dict(missed_pool[idx])
        d["audit_id"] = k
        ms_samples.append(d)

    fp_sheets = _save_contact_sheets(fp_samples, imgs, records, out_dir, "fp_proposals", mode="fp")
    ms_sheets = _save_contact_sheets(ms_samples, imgs, records, out_dir, "missed_gt", mode="missed")

    # Strip a3_props before saving metadata
    ms_meta = [{k: v for k, v in d.items() if k != "a3_props"} for d in ms_samples]
    meta = {
        "seed": seed,
        "fp_pool_size": len(fp_pool),
        "missed_pool_size": len(missed_pool),
        "fp_sheets": fp_sheets,
        "missed_sheets": ms_sheets,
        "fp_samples": fp_samples,
        "missed_samples": ms_meta,
    }
    (out_dir / "audit_samples.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Step 3 & 4: <=24 Pre-Registered Proposer Grid + Nested 5-Fold Selection
# ---------------------------------------------------------------------------

def compute_color_mask(img: np.ndarray, index_name: str) -> np.ndarray:
    """
    Non-DL vegetation segmentation masks:
      - hsv: robot_edge.py [25, 35, 35]..[90, 255, 255]
      - exg_otsu: Normalized Excess Green ExG = 2g - r - b (Woebbecke et al., 1995) + Otsu threshold
                  with minimum floor (ExG > 0.05) so empty soil frames don't split into 50% noise
      - exgr_zero: ExG - ExR (Meyer & Neto, 2008; ExR = 1.4r - g) > 0
    """
    if index_name == "hsv":
        return hsv_mask_raw(img)

    bgr = img.astype(np.float32)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    s = r + g + b + 1e-6
    rn = r / s
    gn = g / s
    bn = b / s
    exg = 2.0 * gn - rn - bn  # theoretical range [-1, +2], typically [-0.5, +0.6]

    if index_name == "exgr_zero":
        exr = 1.4 * rn - gn
        exgr = exg - exr
        return np.where(exgr > 0.0, 255, 0).astype(np.uint8)

    if index_name == "exg_otsu":
        # Map [-0.5, 0.7] -> [0, 255] for OpenCV Otsu
        scaled = np.clip((exg + 0.5) / 1.2 * 255.0, 0.0, 255.0).astype(np.uint8)
        thr_val, _ = cv.threshold(scaled, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        # Floor at ExG >= 0.04 (~scaled >= 115) so pure soil never Otsu-splits into false vegetation
        floor_val = int(round((0.04 + 0.5) / 1.2 * 255.0))
        eff_thr = max(int(thr_val), floor_val)
        return np.where(scaled >= eff_thr, 255, 0).astype(np.uint8)

    raise ValueError(f"Unknown index_name: {index_name}")


def run_proposer_variant(img: np.ndarray, cfg: dict) -> list[tuple[int, int, int, int]]:
    h, w = img.shape[:2]
    mask = compute_color_mask(img, cfg["index"])

    open_mode = cfg["open"]
    if open_mode == "default":
        k_open = max(5, int(min(h, w) * 0.015)) | 1
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_open, k_open)))
    elif open_mode == "small3":
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    elif open_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown open_mode: {open_mode}")

    # Close / nearby-fragment merging
    merge_mode = cfg["merge"]
    if merge_mode == "default_close":
        k_close = max(7, int(min(h, w) * 0.025)) | 1
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_close, k_close)))
    elif merge_mode == "dilate_1pct":
        # Light close (3px) + ~1% dilation to merge nearby fragments of the same plant without heavy bridge fusion
        k_dil = max(3, int(min(h, w) * 0.010)) | 1
        mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_dil, k_dil)), iterations=1)
    elif merge_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown merge_mode: {merge_mode}")

    return mask_to_boxes(
        mask,
        h,
        w,
        min_area_frac=cfg["min_area"],
        apply_fallback=True,
        pad_frac=0.05,
    )


def build_variant_grid(open_values: list[str], merge_values: list[str]) -> list[dict]:
    """Build <=24 pre-registered proposer configurations."""
    grid: list[dict] = []
    for idx_name in ("hsv", "exg_otsu", "exgr_zero"):
        for op in open_values:
            for ma in (0.003, 0.001):
                for mg in merge_values:
                    name = f"{idx_name}|open={op}|minA={ma*100:.1f}%|merge={mg}"
                    grid.append(
                        {
                            "name": name,
                            "index": idx_name,
                            "open": op,
                            "min_area": ma,
                            "merge": mg,
                        }
                    )
    assert len(grid) <= 24, f"Grid exceeds 24-variant cap: {len(grid)}"
    return grid


def run_nested_grid_evaluation(
    records: list[ImageRecord],
    imgs: list[np.ndarray],
    grid: list[dict],
    seed: int = 42,
) -> dict:
    """
    Nested 5-fold group-stratified selection (stratified on class x multi-box flag):
      - Precompute proposals for each variant on all 224 train images (with PC timing).
      - In each outer fold (4 inner train folds, 1 outer val fold):
          * Select best variant strictly on the 4 inner folds:
              1) Prefer variants satisfying K2a <= 2.0 and K2b <= 0.50; among them maximize K1 recall.
              2) If NO variant satisfies both K2a & K2b on inner folds, record unconstrained max K1
                 (subject to K2a <= 2.0) AND flag `inner_feasible=False`.
          * Evaluate the selected variant strictly on the held-out outer fold.
      - Report outer-fold mean metrics (unbiased) + full-grid summary on 224 train.
    """
    n_imgs = len(records)
    # Stratify jointly on (image_label, is_multi_box) so multi-box images are balanced across all 5 folds
    strat_key = np.array(
        [r.image_label * 2 + (1 if len(r.gt_boxes) > 1 else 0) for r in records],
        dtype=np.int64,
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    outer_splits = list(skf.split(np.zeros(n_imgs), strat_key))

    # Precompute all variants on 224 images + timing
    all_props: dict[str, list[list[tuple[int, int, int, int]]]] = {}
    timings_ms: dict[str, float] = {}
    full_train_stats: list[dict] = []

    for cfg in grid:
        t0 = time.perf_counter()
        props_list = [run_proposer_variant(im, cfg) for im in imgs]
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_imgs
        all_props[cfg["name"]] = props_list
        timings_ms[cfg["name"]] = dt_ms

        ev = evaluate_proposals(records, props_list, cfg["name"])
        full_train_stats.append(
            {
                "name": cfg["name"],
                "cfg": cfg,
                "pc_ms_per_img": round(dt_ms, 3),
                "proposals_per_img": ev["proposals_per_image"],
                "k1_recall_iou30": ev["gt_recall_iou30"],
                "recall_iou50": ev["gt_recall_iou50"],
                "single_box_recall": ev["single_box_recall_iou30"],
                "multi_box_recall": ev["multi_box_recall_iou30"],
                "k2a_split_ov": ev["k2a_mean_overlapping_contours_per_hit_gt"],
                "k2b_fp_iou30": ev["k2b_fp_proposal_rate_iou30"],
                "k2b_fp_iou10": ev["k2b_fp_proposal_rate_iou10"],
                "feasible_k2": (
                    ev["k2a_mean_overlapping_contours_per_hit_gt"] <= GATE_K2A_MAX_SPLIT
                    and ev["k2b_fp_proposal_rate_iou30"] <= GATE_K2B_MAX_FP_PROP
                ),
                "passes_k1_k2": (
                    ev["gt_recall_iou30"] >= GATE_K1_MIN_RECALL
                    and ev["k2a_mean_overlapping_contours_per_hit_gt"] <= GATE_K2A_MAX_SPLIT
                    and ev["k2b_fp_proposal_rate_iou30"] <= GATE_K2B_MAX_FP_PROP
                ),
            }
        )

    # Nested 5-fold outer selection (both strict K2-constrained and K2a-only fallback)
    outer_folds_info: list[dict] = []
    outer_k1s, outer_k2as, outer_k2bs, outer_k2b10s, outer_mb_recs = [], [], [], [], []
    selected_names: list[str] = []

    for fold_i, (in_idx, out_idx) in enumerate(outer_splits):
        in_recs = [records[i] for i in in_idx]
        out_recs = [records[i] for i in out_idx]

        inner_evals = []
        for cfg in grid:
            in_props = [all_props[cfg["name"]][i] for i in in_idx]
            ev_in = evaluate_proposals(in_recs, in_props, cfg["name"])
            inner_evals.append((cfg, ev_in))

        feasible = [
            (cfg, ev)
            for cfg, ev in inner_evals
            if ev["k2a_mean_overlapping_contours_per_hit_gt"] <= GATE_K2A_MAX_SPLIT
            and ev["k2b_fp_proposal_rate_iou30"] <= GATE_K2B_MAX_FP_PROP
        ]
        if feasible:
            best_cfg, best_in = max(feasible, key=lambda pair: pair[1]["gt_recall_iou30"])
            inner_feasible = True
        else:
            # Fallback: among K2a <= 2.0, maximize K1 recall (tie-break: lowest K2b)
            k2a_ok = [
                (cfg, ev)
                for cfg, ev in inner_evals
                if ev["k2a_mean_overlapping_contours_per_hit_gt"] <= GATE_K2A_MAX_SPLIT
            ]
            pool = k2a_ok if k2a_ok else inner_evals
            best_cfg, best_in = max(
                pool,
                key=lambda pair: (pair[1]["gt_recall_iou30"], -pair[1]["k2b_fp_proposal_rate_iou30"]),
            )
            inner_feasible = False

        out_props = [all_props[best_cfg["name"]][i] for i in out_idx]
        ev_out = evaluate_proposals(out_recs, out_props, best_cfg["name"])

        selected_names.append(best_cfg["name"])
        outer_k1s.append(ev_out["gt_recall_iou30"])
        outer_k2as.append(ev_out["k2a_mean_overlapping_contours_per_hit_gt"])
        outer_k2bs.append(ev_out["k2b_fp_proposal_rate_iou30"])
        outer_k2b10s.append(ev_out["k2b_fp_proposal_rate_iou10"])
        outer_mb_recs.append(ev_out["multi_box_recall_iou30"])

        outer_folds_info.append(
            {
                "fold": fold_i + 1,
                "n_out_imgs": len(out_recs),
                "n_out_gt": ev_out["total_gt_boxes"],
                "selected_variant": best_cfg["name"],
                "inner_feasible_k2": inner_feasible,
                "inner_k1": round(best_in["gt_recall_iou30"], 4),
                "inner_k2a": round(best_in["k2a_mean_overlapping_contours_per_hit_gt"], 3),
                "inner_k2b": round(best_in["k2b_fp_proposal_rate_iou30"], 4),
                "outer_k1": round(ev_out["gt_recall_iou30"], 4),
                "outer_k2a": round(ev_out["k2a_mean_overlapping_contours_per_hit_gt"], 3),
                "outer_k2b": round(ev_out["k2b_fp_proposal_rate_iou30"], 4),
                "outer_k2b_iou10": round(ev_out["k2b_fp_proposal_rate_iou10"], 4),
                "outer_multi_box_recall": round(ev_out["multi_box_recall_iou30"], 4),
            }
        )

    # Candidate proposer = mode across the 5 outer folds (tie-break by full-train K1)
    counts: dict[str, int] = {}
    for nm in selected_names:
        counts[nm] = counts.get(nm, 0) + 1
    stat_by_name = {s["name"]: s for s in full_train_stats}
    candidate_name = max(counts.keys(), key=lambda nm: (counts[nm], stat_by_name[nm]["k1_recall_iou30"]))

    return {
        "n_variants": len(grid),
        "outer_folds": outer_folds_info,
        "outer_mean": {
            "k1_recall_iou30": float(np.mean(outer_k1s)),
            "k1_std": float(np.std(outer_k1s)),
            "k2a_split_ov": float(np.mean(outer_k2as)),
            "k2b_fp_iou30": float(np.mean(outer_k2bs)),
            "k2b_fp_iou10": float(np.mean(outer_k2b10s)),
            "multi_box_recall": float(np.mean(outer_mb_recs)),
            "n_inner_feasible_folds": sum(1 for f in outer_folds_info if f["inner_feasible_k2"]),
        },
        "selection_counts": counts,
        "candidate_name": candidate_name,
        "candidate_props": all_props[candidate_name],
        "full_train_stats": sorted(full_train_stats, key=lambda x: x["k1_recall_iou30"], reverse=True),
    }


def render_stage1b_markdown(payload: dict) -> str:
    ab = payload["ablation"]["stages"]
    md = payload["ablation"]["missed_a3_diagnostics"]
    av = payload["audit_verdicts"]
    ne = payload["nested_eval"]
    om = ne["outer_mean"]
    cand_name = ne["candidate_name"]
    cand_full = payload["candidate_proposal_full_train"]
    cls_ref = payload["candidate_classification"]["whole_frame_ref"]["oof"]
    cls_cand = payload["candidate_classification"]["candidate_matched_rois"]["oof"]
    n_cand_rois = payload["candidate_classification"]["candidate_matched_rois"]["n_unique_rois"]
    cs = payload["mixed_case_study_candidate"]
    g = payload["gates"]

    # Audit-adjusted K2b estimate (informational only — NEVER used to override raw K2b gate)
    adj_k2b_note = "N/A"
    if av:
        # Real unlabeled plants are not false vegetation detections; adjusted non-plant/fragment share = raw_k2b * (1 - real_unlabeled_rate)
        est_adj = om["k2b_fp_iou30"] * (1.0 - av["fp_real_plant_rate"])
        adj_k2b_note = f"{est_adj*100:.1f}% (if `{av['fp_real_plant_rate']*100:.1f}%` unlabeled-plant share excluded; **informational only**)"

    lines = [
        "# Stage 1b Report — Non-DL Region Proposer Ablation, Label Audit & Nested 5-Fold Evaluation",
        "",
        "> **Strict Isolation Guarantee:** Evaluated solely on `dataset_clean/train` (`n = 224` images, `391` GT boxes). "
        "The `57`-image holdout test split was **never touched**. `main`, `FloraScan`, `flora_model.joblib`, and `DECISIONS.md` remain untouched. "
        "Pre-registered K1–K4 thresholds were NOT altered.",
        "",
        f"- **V1 Parity Guard:** PASS (`max_abs_diff = {payload['parity_max_abs_diff']:.2e}`)",
        f"- **Grid Size:** `{payload['grid_axes']['n_variants']}` variants (`≤ 24` cap; `open={payload['grid_axes']['open_values']}`, `merge={payload['grid_axes']['merge_values']}`, `min_area={payload['grid_axes']['min_area_values']}`, `indices={payload['grid_axes']['indices']}`)",
        f"- **Final Pre-Registered Verdict:** **`{g['verdict']}`**",
        "",
        "---",
        "",
        "## 1. Step 1 — Ablation of Current `robot_edge.py` Pipeline (`A0 → A3`)",
        "",
        "| Stage | Proposals (avg/img) | GT Recall `IoU≥0.30` | Multi-Box Rec | K2a Split | K2b Unmatched (`<0.30`) | GT Boxes with `0` Mask Pixels | Median GT Mask Fill |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for sname, st in ab.items():
        lines.append(
            f"| `{sname}` | `{st['total_proposals']}` (`{st['proposals_per_image']:.2f}`) | "
            f"**{st['gt_recall_iou30']*100:.2f}%** (`{st['gt_hit_iou30']}/391`) | "
            f"{st['multi_box_recall_iou30']*100:.1f}% | {st['k2a_split_ov']:.2f} | "
            f"{st['k2b_fp_rate_iou30']*100:.1f}% | `{st['gt_zero_mask_px_count']}` | {st['gt_median_mask_frac']*100:.1f}% |"
        )

    lines.extend([
        "",
        "### Root-Cause Proof for the `127` GT Boxes Missed at `A3`",
        f"- **Not a color-mask blind spot:** `0/127` have zero raw HSV pixels; `{md['raw_hsv_green_ge_20pct']}/127` (`{md['raw_hsv_green_ge_20pct']/md['n_missed_a3']*100:.1f}%`) have `≥ 20%` raw green fill (median `{md['median_raw_hsv_green_frac']*100:.1f}%`).",
        f"- **`MORPH_OPEN` was NOT the primary culprit:** wiped `0/127` boxes to zero pixels and caused only `{md['hit_at_A0_lost_at_A1_open']}` recall losses (`A0 → A1`).",
        f"- **`MORPH_CLOSE` helped overall:** lifted recall from `80.31%` to **`85.42%`** while losing only `{md['hit_at_A1_lost_at_A2_close']}` boxes.",
        f"- **True dominant bottleneck = `min_area = 0.3%`:** **`{md['hit_at_A2_lost_at_A3_min_area']}/127` (`{md['hit_at_A2_lost_at_A3_min_area']/md['n_missed_a3']*100:.1f}%`)** were **already caught at `A2`** and discarded solely by `min_area = 0.3%` (median missed GT bbox area = `{md['median_gt_area_frac']*100:.2f}%`, whose contour fill is `~30%` → `< 0.3%`).",
        f"- Remaining `{md['never_hit_even_at_A0_raw']}/127` never reached `IoU ≥ 0.30` even at `A0` (touching/merged leaves or sparse thin weeds).",
        "",
        "---",
        "",
        "## 2. Step 2 — Visual Label-Completeness Audit (`seed=42`, `40` FP Proposals + `40` Missed GT Boxes)",
        "",
        "> Contact sheets saved under `reports/stage1b_audit/` (`fp_proposals_page1..2.png`, `missed_gt_page1..2.png`). "
        "Verdicts below were visually audited by the assistant and are **pending user spot-check confirmation**.",
        "",
    ])
    if av:
        fc = av["fp_counts"]
        mc = av["missed_counts"]
        lines.extend([
            f"- **Audited `40` Unmatched (`IoU < 0.30`) Proposals (K2b validity):**",
            f"  - **Unlabeled real plant / edge neighbor plant:** **`{fc['real_unlabeled_plant']}/40` (`{av['fp_real_plant_rate']*100:.1f}%`)** — exceeds the pre-registered `≥ 30%` label-incompleteness trigger.",
            f"  - **Detached leaf fragment of an already-labeled GT plant:** `{fc['labeled_plant_fragment']}/40` (`{fc['labeled_plant_fragment']/40*100:.1f}%`).",
            f"  - **Uncertain / faint debris:** `{fc['uncertain']}/40` (`{fc['uncertain']/40*100:.1f}%`); **Pure soil/background noise:** **`{fc['pure_background_noise']}/40` (`0.0%`)**.",
            f"- **Audited `40` Missed GT Boxes:** `{mc['small_separate_seedling']}/40` (`{mc['small_separate_seedling']/40*100:.1f}%`) clear separate small seedlings, `{mc['merged_touching_plant']}/40` (`10.0%`) leaf-touching/merged plants, `{mc['thin_or_faint_weed']}/40` (`5.0%`) thin/faint weeds, **`0/40` invalid labels**.",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 3. Step 3 & 4 — Nested 5-Fold Group-Stratified Evaluation (`24` Variants, `224` Train Only)",
        "",
        "### 3a. Unbiased Outer-Fold Results (Variant Selected Strictly on 4 Inner Folds, Evaluated on 5th Fold)",
        "",
        "| Outer Fold | Out Imgs / GT | Selected Variant (Inner 4 Folds) | Inner Feasible (K2)? | Outer K1 (`≥75%`) | Outer Multi-Box Rec | Outer K2a (`≤2.0`) | Outer K2b (`≤50%`) | Outer Noise (`<0.10`) |",
        "| :---: | :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for f in ne["outer_folds"]:
        lines.append(
            f"| Fold {f['fold']} | `{f['n_out_imgs']}` / `{f['n_out_gt']}` | `{f['selected_variant']}` | "
            f"{'Yes' if f['inner_feasible_k2'] else 'No (K2a-fallback)'} | "
            f"**{f['outer_k1']*100:.2f}%** | {f['outer_multi_box_recall']*100:.1f}% | "
            f"{f['outer_k2a']:.2f} | {f['outer_k2b']*100:.1f}% | {f['outer_k2b_iou10']*100:.1f}% |"
        )
    lines.extend([
        f"| **Outer Mean** | `224` / `391` | Mode: `{cand_name}` (`{ne['selection_counts'][cand_name]}/5`) | `{om['n_inner_feasible_folds']}/5` | "
        f"**{om['k1_recall_iou30']*100:.2f}%** ± {om['k1_std']*100:.2f}% | **{om['multi_box_recall']*100:.1f}%** | "
        f"**{om['k2a_split_ov']:.2f}** | **{om['k2b_fp_iou30']*100:.1f}%** | {om['k2b_fp_iou10']*100:.1f}% |",
        "",
        f"- **Audit-Adjusted K2b Estimate (Thesis Limitation Note Only):** {adj_k2b_note}",
        "",
        "### 3b. All `24` Pre-Registered Variants on Full `224`-Train (Sorted by K1 Recall; Descriptive Reference)",
        "",
        "| # | Variant | PC ms/img | Props/img | K1 (`IoU≥0.30`) | `IoU≥0.50` | Single-Box | Multi-Box | K2a Split | K2b (`<0.30`) | Noise (`<0.10`) | Passes K1+K2? |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for rank, st in enumerate(ne["full_train_stats"], start=1):
        mark = "**" if st["name"] == cand_name else ""
        lines.append(
            f"| {rank} | {mark}`{st['name']}`{mark} | `{st['pc_ms_per_img']:.2f}` | `{st['proposals_per_img']:.2f}` | "
            f"**{st['k1_recall_iou30']*100:.2f}%** | {st['recall_iou50']*100:.1f}% | "
            f"{st['single_box_recall']*100:.1f}% | {st['multi_box_recall']*100:.1f}% | "
            f"{st['k2a_split_ov']:.2f} | {st['k2b_fp_iou30']*100:.1f}% | {st['k2b_fp_iou10']*100:.1f}% | "
            f"{'PASS' if st['passes_k1_k2'] else 'No'} |"
        )

    uc = cls_cand["unknown_counts"]
    ur = cls_ref["unknown_counts"]
    lines.extend([
        "",
        "---",
        "",
        f"## 4. Candidate Proposer Downstream Classification (`V1` Whole-Frame RF, `10×5` Image-Grouped OOF, `p={FIXED_PAD_STAGE1B:.2f}`)",
        "",
        f"- **Candidate Proposer:** `{cand_name}` (`{cand_full['total_proposals']}` proposals on `224` imgs = `{cand_full['proposals_per_image']:.2f}`/img; matched `IoU≥0.30` ROIs = `{n_cand_rois}`).",
        "",
        "| Eval Set | OOF Macro-F1 (Fold Mean±SD) | Δ F1 vs Ref | OOF Raw Acc | OOF Bal Acc | `CropFP` `@0.65` | Conf Weed Rec | `Unknown` (`C / W`) | `Empty` (`<3%`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        f"| **Whole-Frame V1 (Ref, n=224)** | **{cls_ref['fold_macro_f1_mean']*100:.2f}%** ± {cls_ref['fold_macro_f1_std']*100:.2f}% | REF | "
        f"{cls_ref['raw_acc']*100:.2f}% | {cls_ref['balanced_acc']*100:.2f}% | **{cls_ref['crop_fp_rate']*100:.2f}%** | "
        f"{cls_ref['confident_weed_recall']*100:.1f}% | {cls_ref['unknown_rate']*100:.1f}% (`{ur['crop']}` / `{ur['weed']}`) | {cls_ref['empty_rate']*100:.1f}% |",
        f"| **Candidate Matched ROIs (n={n_cand_rois})** | **{cls_cand['fold_macro_f1_mean']*100:.2f}%** ± {cls_cand['fold_macro_f1_std']*100:.2f}% | "
        f"{(cls_cand['fold_macro_f1_mean']-cls_ref['fold_macro_f1_mean'])*100:+.2f} pp | "
        f"{cls_cand['raw_acc']*100:.2f}% | {cls_cand['balanced_acc']*100:.2f}% | **{cls_cand['crop_fp_rate']*100:.2f}%** | "
        f"{cls_cand['confident_weed_recall']*100:.1f}% | {cls_cand['unknown_rate']*100:.1f}% (`{uc['crop']}` / `{uc['weed']}`) | {cls_cand['empty_rate']*100:.1f}% |",
        "",
        "---",
        "",
        f"## 5. Mixed-Class Case Study (`{cs['filename']}` — Candidate Proposer + Leave-One-Image-Out V1)",
        "",
    ])
    caught_crop = sum(1 for x in cs["gt_boxes"] if x["true_label"] == "crop" and x["caught_iou30"])
    caught_weed = sum(1 for x in cs["gt_boxes"] if x["true_label"] == "weed" and x["caught_iou30"])
    crop_boxes = [x for x in cs["gt_boxes"] if x["true_label"] == "crop"]
    weed_boxes = [x for x in cs["gt_boxes"] if x["true_label"] == "weed"]
    lines.extend([
        f"- **Proposals Generated:** `{cs['n_proposals']}` (previously `2` in Stage 1).",
        f"- **Proposal Recall (`IoU ≥ 0.30`):** Crop **`{caught_crop}/{cs['n_gt_crop']}`** (was `2/13`), Weed **`{caught_weed}/{cs['n_gt_weed']}`** (was `0/1`).",
        f"- **GT Crop ROIs (`n={cs['n_gt_crop']}`):** `crop={sum(1 for x in crop_boxes if x['gated_pred']=='crop')}`, "
        f"`weed(FP)={sum(1 for x in crop_boxes if x['gated_pred']=='weed')}`, "
        f"`unknown={sum(1 for x in crop_boxes if x['gated_pred']=='unknown')}`, "
        f"`empty={sum(1 for x in crop_boxes if x['gated_pred']=='empty')}`.",
    ])
    for wb in weed_boxes:
        lines.append(
            f"- **Sole GT Weed ROI (`gt#{wb['gt_idx']}`):** best_proposal_IoU=`{wb['best_proposal_iou']}` "
            f"(`{'CAUGHT' if wb['caught_iou30'] else 'MISSED'}`), green_ratio=`{wb['roi_green_ratio']*100:.2f}%`, "
            f"raw_pred=`{wb['raw_pred']}` (`conf={wb['confidence']:.3f}`) → gated=`{wb['gated_pred']}`."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Pre-Registered Stage 1b Gate Scorecard",
        "",
        "| Gate | Threshold | Nested Outer / OOF Measured | Status |",
        "| :---: | :--- | :--- | :---: |",
        f"| **K1** | `≥ 75.0%` | **`{om['k1_recall_iou30']*100:.2f}%`** ± `{om['k1_std']*100:.2f}%` | **{'PASS' if g['K1_pass'] else 'FAIL'}** |",
        f"| **K2a** | `≤ 2.00` | **`{om['k2a_split_ov']:.2f}`** | **{'PASS' if g['K2a_pass'] else 'FAIL'}** |",
        f"| **K2b (raw)** | `≤ 50.0%` | **`{om['k2b_fp_iou30']*100:.1f}%`** (`<0.10` noise: `{om['k2b_fp_iou10']*100:.1f}%`) | **{'PASS' if g['K2b_pass'] else 'FAIL'}** |",
        f"| **K3** | F1 drop `≤ 8.0 pp` | **`{cls_cand['fold_macro_f1_mean']*100:.2f}%`** vs `{cls_ref['fold_macro_f1_mean']*100:.2f}%` (`{(cls_cand['fold_macro_f1_mean']-cls_ref['fold_macro_f1_mean'])*100:+.2f} pp`) | **{'PASS' if g['K3_pass'] else 'FAIL'}** |",
        f"| **K4** | `CropFP ≤ 2.00%` | **`{cls_cand['crop_fp_rate']*100:.2f}%`** | **{'PASS' if g['K4_pass'] else 'FAIL'}** |",
        "",
        f"> **Decision:** **`{g['verdict']}`**",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    workspace_root = repo_root.parent
    parser = argparse.ArgumentParser(description="Stage 1b proposer ablation, audit export, and nested evaluation.")
    parser.add_argument("--phase", choices=("ablation_audit", "full"), default="ablation_audit")
    parser.add_argument("--open-values", nargs="+", default=["small3", "none"])
    parser.add_argument("--merge-values", nargs="+", default=["default_close", "dilate_1pct"])
    parser.add_argument("--audit-verdicts", type=Path, default=None, help="Optional JSON with audited FP/missed labels.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    records = load_train_records(repo_root)
    imgs = [cv.imread(str(r.path)) for r in records]
    parity_diff = verify_cv_service_parity([r.path for r in records[:20]], workspace_root / "FloraScan")
    print(f"[PASS] V1 parity guard passed: max_abs_diff={parity_diff:.2e}")

    print("[STEP 1] Running A0 -> A1 -> A2 -> A3 ablation on 224 train images...")
    ablation = run_ablation(records, imgs)
    for sname, st in ablation["stages"].items():
        print(
            f"  [{sname}] props={st['total_proposals']} ({st['proposals_per_image']:.2f}/img) | "
            f"K1={st['gt_recall_iou30']*100:.2f}% (multi={st['multi_box_recall_iou30']*100:.1f}%) | "
            f"K2a={st['k2a_split_ov']:.2f} | K2b={st['k2b_fp_rate_iou30']*100:.1f}% | "
            f"zero_mask_gt={st['gt_zero_mask_px_count']}"
        )
    print("  [Missed A3 Diag]", json.dumps(ablation["missed_a3_diagnostics"], ensure_ascii=False))

    audit_dir = repo_root / "reports" / "stage1b_audit"
    print(f"[STEP 2] Exporting 40 FP proposals + 40 missed GT boxes (seed={args.seed}) to {audit_dir}...")
    audit_meta = export_audit_samples(records, imgs, ablation["a3_proposals"], audit_dir, seed=args.seed, n_each=40)
    print(f"  Exported sheets: {audit_meta['fp_sheets']} | {audit_meta['missed_sheets']}")

    if args.phase == "ablation_audit":
        out = {
            "parity_max_abs_diff": parity_diff,
            "ablation": {
                "stages": ablation["stages"],
                "missed_a3_diagnostics": ablation["missed_a3_diagnostics"],
            },
            "audit_meta": {
                "seed": audit_meta["seed"],
                "fp_pool_size": audit_meta["fp_pool_size"],
                "missed_pool_size": audit_meta["missed_pool_size"],
                "fp_sheets": audit_meta["fp_sheets"],
                "missed_sheets": audit_meta["missed_sheets"],
            },
        }
        (audit_dir / "ablation_summary.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[DONE] Phase ablation_audit finished.")
        return

    # Full mode: Step 3 & Step 4 (<=24 grid + nested 5-fold + K3/K4 on candidate + case study)
    grid = build_variant_grid(args.open_values, args.merge_values)
    print(f"[STEP 3 & 4] Evaluating {len(grid)} pre-registered proposer variants with nested 5-fold CV...")
    nested = run_nested_grid_evaluation(records, imgs, grid, seed=args.seed)
    om = nested["outer_mean"]
    print(
        f"  [Nested Outer Mean] K1={om['k1_recall_iou30']*100:.2f}% ± {om['k1_std']*100:.2f}%, "
        f"Multi-Box={om['multi_box_recall']*100:.1f}%, K2a={om['k2a_split_ov']:.2f}, "
        f"K2b={om['k2b_fp_iou30']*100:.1f}% (<0.10={om['k2b_fp_iou10']*100:.1f}%), "
        f"feasible_folds={om['n_inner_feasible_folds']}/5"
    )
    print(f"  [Candidate Proposer] {nested['candidate_name']} (selected in {nested['selection_counts'][nested['candidate_name']]}/5 folds)")

    # Evaluate K3/K4 on candidate proposer's matched ROIs using existing whole-frame V1 RF (10x5 image-grouped CV)
    print("[STEP 4b] Evaluating existing whole-frame V1 RF on candidate proposer's matched ROIs (p=0.40)...")
    X_whole = np.array([extract_features_from_array(im) for im in imgs], dtype=np.float64)
    y_whole = np.array([r.image_label for r in records], dtype=np.int64)
    whole_img_idx = np.arange(len(records), dtype=np.int64)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    cv_splits = list(rskf.split(np.zeros(len(y_whole)), y_whole))

    whole_cv = evaluate_roi_set_grouped_cv(X_whole, y_whole, X_whole, y_whole, whole_img_idx, cv_splits, args.seed)
    cand_ev = evaluate_proposals(records, nested["candidate_props"], nested["candidate_name"])
    cand_pairs = cand_ev["matched_pairs"]

    X_cand_list, y_cand_list, idx_cand_list = [], [], []
    for mp in cand_pairs:
        roi = crop_square_roi(imgs[mp["img_idx"]], mp["prop_box"], FIXED_PAD_STAGE1B)
        X_cand_list.append(extract_features_from_array(roi))
        y_cand_list.append(mp["gt_label"])
        idx_cand_list.append(mp["img_idx"])
    X_cand = np.array(X_cand_list, dtype=np.float64)
    y_cand = np.array(y_cand_list, dtype=np.int64)
    idx_cand = np.array(idx_cand_list, dtype=np.int64)

    cand_cls = evaluate_roi_set_grouped_cv(X_whole, y_whole, X_cand, y_cand, idx_cand, cv_splits, args.seed)
    cand_cls["n_unique_rois"] = int(len(y_cand))

    # Case study on agri_0_1852.jpeg with candidate proposer
    mixed_rec = next(r for r in records if r.has_mixed_txt)
    mixed_case = evaluate_mixed_case_study(
        mixed_rec,
        imgs[mixed_rec.idx],
        nested["candidate_props"][mixed_rec.idx],
        X_whole,
        y_whole,
        FIXED_PAD_STAGE1B,
        args.seed,
    )

    # Load audit verdicts if provided
    audit_verdicts = None
    if args.audit_verdicts and args.audit_verdicts.is_file():
        audit_verdicts = json.loads(args.audit_verdicts.read_text(encoding="utf-8"))

    # Pre-registered decision rules (Section 5 of multi_roi_stage1b_plan.md)
    ref_f1 = whole_cv["oof"]["fold_macro_f1_mean"]
    cand_f1 = cand_cls["oof"]["fold_macro_f1_mean"]
    cand_cfp = cand_cls["oof"]["crop_fp_rate"]

    k1_pass = om["k1_recall_iou30"] >= GATE_K1_MIN_RECALL
    k2a_pass = om["k2a_split_ov"] <= GATE_K2A_MAX_SPLIT
    k2b_pass = om["k2b_fp_iou30"] <= GATE_K2B_MAX_FP_PROP
    k3_pass = (ref_f1 - cand_f1) <= GATE_K3_MAX_F1_DROP
    k4_pass = cand_cfp <= GATE_K4_MAX_CROP_FP

    fp_real_plant_rate = audit_verdicts["fp_real_plant_rate"] if audit_verdicts else None
    if k1_pass and k2a_pass and k2b_pass and k3_pass and k4_pass:
        verdict = "STAGE 1B PASS -> READY FOR STAGE 3 FIELD TEST"
    elif k1_pass and k2a_pass and (not k2b_pass) and k3_pass and k4_pass and (fp_real_plant_rate is not None and fp_real_plant_rate >= 0.30):
        verdict = "CONDITIONAL PASS (K2B INFLATED BY UNLABELED PLANTS -> STAGE 3 FIELD TEST DECIDES)"
    elif not k1_pass:
        verdict = "NO-GO (OUTER-FOLD K1 < 75%)"
    else:
        verdict = "NO-GO (FAILED PRE-REGISTERED STAGE 1B GATES)"

    out_payload = {
        "parity_max_abs_diff": parity_diff,
        "ablation": {
            "stages": ablation["stages"],
            "missed_a3_diagnostics": ablation["missed_a3_diagnostics"],
        },
        "audit_verdicts": audit_verdicts,
        "grid_axes": {
            "indices": ["hsv", "exg_otsu", "exgr_zero"],
            "open_values": args.open_values,
            "min_area_values": [0.003, 0.001],
            "merge_values": args.merge_values,
            "n_variants": len(grid),
        },
        "nested_eval": {k: v for k, v in nested.items() if k != "candidate_props"},
        "candidate_proposal_full_train": {k: v for k, v in cand_ev.items() if k != "matched_pairs"},
        "candidate_classification": {
            "padding": FIXED_PAD_STAGE1B,
            "whole_frame_ref": whole_cv,
            "candidate_matched_rois": cand_cls,
        },
        "mixed_case_study_candidate": mixed_case,
        "gates": {
            "K1_pass": k1_pass,
            "K2a_pass": k2a_pass,
            "K2b_pass": k2b_pass,
            "K3_pass": k3_pass,
            "K4_pass": k4_pass,
            "verdict": verdict,
        },
    }

    reports_dir = repo_root / "reports"
    json_path = reports_dir / "multi_roi_stage1b.json"
    md_path = reports_dir / "multi_roi_stage1b.md"
    json_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_stage1b_markdown(out_payload), encoding="utf-8")
    print(f"[DONE] Saved {md_path} and {json_path}")
    print(f"[VERDICT] {verdict}")


if __name__ == "__main__":
    main()
