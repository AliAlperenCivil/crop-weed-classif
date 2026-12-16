#!/usr/bin/env python3
"""
Stage 0 (Read-Only, Model-Free): Structural Quality & Classical-ML Feasibility Audit
for External Multi-Plant Candidate Datasets (ACRE and Mendeley NDSU).

Strictly read-only on _candidate_datasets/. Trains NO plant classifier and inspects
NO test accuracy. Evaluates purely structural/physical criteria:
  1. Image/box counts, crop/weed balance, boxes per frame (mean/median/P90/max)
  2. Single-frame crop + weed co-occurrence
  3. Box-to-box overlap (overall & cross-class crop-weed touching/IoU)
  4. Box pixel resolution at native scale and 640px robot-camera scale
  5. Sampled HSV green-component vs GT completeness & non-green GT fraction
  6. Consecutive-frame / acquisition-burst leakage risk (timestamps & cosine sim)
  7. Soil-ring / background HSV color confounding (model-free AUC on M==0 pixels)
  8. Estimated Raspberry Pi 4B per-frame latency upper-bound (N_ROI * 85.89 ms)
  9. Annotated visual contact sheets for human inspection (stage0_visual_samples/)
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score


WORKSPACE_ROOT = Path(r"C:\Uygulamalar\Code\FloraScan-Workspace")
CANDIDATE_ROOT = WORKSPACE_ROOT / "_candidate_datasets"
ACRE_ROOT = CANDIDATE_ROOT / "The_ACRE_Crop-Weed_Dataset"
MENDELEY_ROOT = (
    CANDIDATE_ROOT
    / "Weed-crop dataset in precision agriculture Resource for AI-based robotic weed control systems"
    / "Weed-crop RGB dataset"
)
REPO_ROOT = WORKSPACE_ROOT / "crop-weed-classif"
OUT_DIR = REPO_ROOT / "reports" / "external_multi_roi"
SAMPLE_IMG_DIR = OUT_DIR / "stage0_visual_samples"

# Production HSV green thresholds (exact mirror of robustness_common.py / V1)
LOWER_GREEN = np.array([35, 40, 40], dtype=np.uint8)
UPPER_GREEN = np.array([85, 255, 255], dtype=np.uint8)

# ADR-08 Pi 4B static V1 inference time per single ROI (ms)
PI_MS_PER_ROI = 85.89

# Mendeley 13-class mapping (verified identical across all 8 crop folders)
MENDELEY_CROP_IDS = {0, 1, 2, 3, 4, 7, 10, 11}
MENDELEY_WEED_IDS = {5, 6, 8, 9, 12}

SEED = 42
PIXEL_SAMPLE_PER_SUBSET = 25
ADJ_SIM_MAX_PAIRS = 60
TARGET_LONG_EDGE = 640


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str  # "crop" or "weed"
    raw_name: str = ""

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)


@dataclass
class FrameRecord:
    dataset: str
    subset: str
    batch: str
    image_path: Path
    width: int
    height: int
    timestamp_ms: int | None = None
    boxes: list[Box] = field(default_factory=list)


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
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def load_acre_records() -> tuple[list[FrameRecord], dict]:
    coco_path = ACRE_ROOT / "data" / "ACRE_COCO_annotations.json"
    split_path = ACRE_ROOT / "split_dictionary.json"
    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_map = {c["id"]: c["name"].lower() for c in coco["categories"]}
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    unexpected_cats = set()
    for ann in coco["annotations"]:
        cid = ann["category_id"]
        cname = cat_map.get(cid, f"unknown_{cid}")
        if cname not in ("crop", "weed"):
            unexpected_cats.add(cname)
        anns_by_img[ann["image_id"]].append(ann)

    records: list[FrameRecord] = []
    missing_files = 0
    for im in coco["images"]:
        rel = Path(im["file_name"])
        parts = rel.parts
        subset = parts[0] if len(parts) >= 2 else "unknown"
        batch = f"{parts[0]}/{parts[1]}" if len(parts) >= 3 else subset
        img_path = ACRE_ROOT / "data" / rel
        if not img_path.exists():
            missing_files += 1
        w = int(im["width"])
        h = int(im["height"])
        boxes: list[Box] = []
        for ann in anns_by_img.get(im["id"], []):
            cname = cat_map.get(ann["category_id"], "unknown")
            if cname not in ("crop", "weed"):
                continue
            bx, by, bw, bh = ann["bbox"]
            raw_name = ""
            attrs = ann.get("attributes")
            if isinstance(attrs, dict):
                raw_name = str(attrs.get("plant_name", ""))
            boxes.append(
                Box(
                    x1=max(0.0, float(bx)),
                    y1=max(0.0, float(by)),
                    x2=min(float(w), float(bx + bw)),
                    y2=min(float(h), float(by + bh)),
                    cls=cname,
                    raw_name=raw_name,
                )
            )
        records.append(
            FrameRecord(
                dataset="ACRE",
                subset=subset,
                batch=batch,
                image_path=img_path,
                width=w,
                height=h,
                timestamp_ms=None,
                boxes=boxes,
            )
        )

    # Check split_dictionary.json batch leakage
    split_leakage = {}
    if split_path.exists():
        sp = json.loads(split_path.read_text(encoding="utf-8"))
        fname_to_batch = {r.image_path.name: r.batch for r in records}
        for split_name, mapping in sp.items():
            batches = sorted({fname_to_batch.get(fn, "MISSING") for fn in mapping.keys()})
            split_leakage[split_name] = {"n_images": len(mapping), "n_batches": len(batches)}

    meta = {
        "missing_files": missing_files,
        "unexpected_cats": sorted(unexpected_cats),
        "split_dictionary_batch_leakage": split_leakage,
    }
    return records, meta


def parse_mendeley_timestamp(filename: str) -> int | None:
    m = re.search(r"(\d{13})", filename)
    if m:
        return int(m.group(1))
    return None


def load_mendeley_records() -> tuple[list[FrameRecord], dict]:
    records: list[FrameRecord] = []
    missing_labels = 0
    bad_lines = 0
    class_names: list[str] = []

    for sub_dir in sorted(p for p in MENDELEY_ROOT.iterdir() if p.is_dir()):
        subset = sub_dir.name
        cfile = sub_dir / "classes.txt"
        if cfile.exists() and not class_names:
            class_names = [line.strip() for line in cfile.read_text(encoding="utf-8").splitlines() if line.strip()]

        jpgs = sorted(
            [p for p in sub_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        )
        for img_path in jpgs:
            with Image.open(img_path) as im:
                w, h = im.size
            txt_path = img_path.with_suffix(".txt")
            boxes: list[Box] = []
            if not txt_path.exists():
                missing_labels += 1
            else:
                for raw_line in txt_path.read_text(encoding="utf-8").splitlines():
                    parts = raw_line.strip().split()
                    if not parts:
                        continue
                    if len(parts) < 5:
                        bad_lines += 1
                        continue
                    cid = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                    if cid in MENDELEY_CROP_IDS:
                        cls = "crop"
                    elif cid in MENDELEY_WEED_IDS:
                        cls = "weed"
                    else:
                        bad_lines += 1
                        continue
                    x1 = max(0.0, (cx - bw / 2.0) * w)
                    y1 = max(0.0, (cy - bh / 2.0) * h)
                    x2 = min(float(w), (cx + bw / 2.0) * w)
                    y2 = min(float(h), (cy + bh / 2.0) * h)
                    raw_name = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
                    boxes.append(Box(x1=x1, y1=y1, x2=x2, y2=y2, cls=cls, raw_name=raw_name))

            records.append(
                FrameRecord(
                    dataset="Mendeley",
                    subset=subset,
                    batch=subset,
                    image_path=img_path,
                    width=w,
                    height=h,
                    timestamp_ms=parse_mendeley_timestamp(img_path.name),
                    boxes=boxes,
                )
            )

    meta = {
        "missing_labels": missing_labels,
        "bad_lines": bad_lines,
        "classes": class_names,
    }
    return records, meta


def compute_geometry_metrics(records: list[FrameRecord]) -> dict:
    n_images = len(records)
    if n_images == 0:
        return {}

    box_counts = []
    n_crop = 0
    n_weed = 0
    n_mixed = 0
    n_crop_only = 0
    n_weed_only = 0
    n_empty = 0

    total_boxes = 0
    any_ov_10 = 0
    any_ov_25 = 0
    cross_ov_00 = 0
    cross_ov_10 = 0
    crop_touched_10 = 0

    native_lt20 = 0
    native_lt32 = 0
    s640_lt20 = 0
    s640_lt32 = 0

    widths = [r.width for r in records]
    heights = [r.height for r in records]
    crop_species_counts: dict[str, int] = defaultdict(int)
    weed_species_counts: dict[str, int] = defaultdict(int)

    for r in records:
        nb = len(r.boxes)
        box_counts.append(nb)
        has_c = any(b.cls == "crop" for b in r.boxes)
        has_w = any(b.cls == "weed" for b in r.boxes)
        if has_c and has_w:
            n_mixed += 1
        elif has_c:
            n_crop_only += 1
        elif has_w:
            n_weed_only += 1
        else:
            n_empty += 1

        scale = TARGET_LONG_EDGE / float(max(r.width, r.height))
        coords = [(b.x1, b.y1, b.x2, b.y2) for b in r.boxes]

        for i, b in enumerate(r.boxes):
            total_boxes += 1
            if b.cls == "crop":
                n_crop += 1
                crop_species_counts[b.raw_name] += 1
            else:
                n_weed += 1
                weed_species_counts[b.raw_name] += 1

            min_side = min(b.w, b.h)
            if min_side < 20.0:
                native_lt20 += 1
            if min_side < 32.0:
                native_lt32 += 1
            if min_side * scale < 20.0:
                s640_lt20 += 1
            if min_side * scale < 32.0:
                s640_lt32 += 1

            max_any = 0.0
            max_cross = 0.0
            for j, b2 in enumerate(r.boxes):
                if i == j:
                    continue
                iou = box_iou(coords[i], coords[j])
                if iou > max_any:
                    max_any = iou
                if b.cls != b2.cls and iou > max_cross:
                    max_cross = iou

            if max_any >= 0.10:
                any_ov_10 += 1
            if max_any >= 0.25:
                any_ov_25 += 1
            if max_cross > 0.0:
                cross_ov_00 += 1
            if max_cross >= 0.10:
                cross_ov_10 += 1
                if b.cls == "crop":
                    crop_touched_10 += 1

    arr = np.array(box_counts, dtype=float)
    mean_b = float(np.mean(arr))
    med_b = float(np.median(arr))
    p90_b = float(np.percentile(arr, 90))
    max_b = int(np.max(arr))

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den > 0 else 0.0

    # Timestamp burst sessions if timestamps exist
    ts_list = sorted(r.timestamp_ms for r in records if r.timestamp_ms is not None)
    burst_info = {}
    if len(ts_list) >= 2:
        diffs_s = np.diff(ts_list) / 1000.0
        burst_info = {
            "n_timestamped": len(ts_list),
            "median_dt_s": round(float(np.median(diffs_s)), 2),
            "p90_dt_s": round(float(np.percentile(diffs_s, 90)), 2),
            "sessions_gap_10s": int(1 + np.sum(diffs_s > 10.0)),
            "sessions_gap_30s": int(1 + np.sum(diffs_s > 30.0)),
            "sessions_gap_120s": int(1 + np.sum(diffs_s > 120.0)),
            "sessions_gap_600s": int(1 + np.sum(diffs_s > 600.0)),
        }

    return {
        "n_images": n_images,
        "median_res": f"{int(np.median(widths))}x{int(np.median(heights))}",
        "n_boxes": total_boxes,
        "n_crop_boxes": n_crop,
        "n_weed_boxes": n_weed,
        "crop_box_pct": pct(n_crop, total_boxes),
        "weed_box_pct": pct(n_weed, total_boxes),
        "boxes_mean": round(mean_b, 2),
        "boxes_median": round(med_b, 1),
        "boxes_p90": round(p90_b, 1),
        "boxes_max": max_b,
        "n_mixed_frames": n_mixed,
        "mixed_frame_pct": pct(n_mixed, n_images),
        "n_crop_only_frames": n_crop_only,
        "n_weed_only_frames": n_weed_only,
        "n_empty_frames": n_empty,
        "any_overlap_10_pct": pct(any_ov_10, total_boxes),
        "any_overlap_25_pct": pct(any_ov_25, total_boxes),
        "cross_touch_gt0_pct": pct(cross_ov_00, total_boxes),
        "cross_overlap_10_pct": pct(cross_ov_10, total_boxes),
        "crop_touched_by_weed_10_pct": pct(crop_touched_10, n_crop),
        "native_lt20_pct": pct(native_lt20, total_boxes),
        "native_lt32_pct": pct(native_lt32, total_boxes),
        "s640_lt20_pct": pct(s640_lt20, total_boxes),
        "s640_lt32_pct": pct(s640_lt32, total_boxes),
        "est_pi_ms_mean_gt": round(mean_b * PI_MS_PER_ROI, 1),
        "est_pi_ms_p90_gt": round(p90_b * PI_MS_PER_ROI, 1),
        "n_batches": len({r.batch for r in records}),
        "burst_info": burst_info,
        "top_crop_species": dict(sorted(crop_species_counts.items(), key=lambda x: -x[1])[:5]),
        "top_weed_species": dict(sorted(weed_species_counts.items(), key=lambda x: -x[1])[:5]),
    }


def resize_long_edge(img: np.ndarray, target: int = TARGET_LONG_EDGE) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = target / float(max(h, w))
    if scale >= 1.0:
        return img, 1.0
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv.resize(img, (nw, nh), interpolation=cv.INTER_AREA), scale


def run_pixel_sample_audit(
    records: list[FrameRecord],
    sample_key: str,
    rng: np.random.Generator,
    save_contact_sheet: bool = True,
) -> dict:
    # Sort chronologically / by name for adjacent-frame similarity
    sorted_recs = sorted(
        records,
        key=lambda r: (r.batch, r.timestamp_ms if r.timestamp_ms is not None else 0, r.image_path.name),
    )

    # 1. Sampled green-component completeness + soil-ring HSV bias
    n_sample = min(PIXEL_SAMPLE_PER_SUBSET, len(sorted_recs))
    sample_idx = sorted(rng.choice(len(sorted_recs), size=n_sample, replace=False).tolist())
    sample_recs = [sorted_recs[i] for i in sample_idx]

    total_green_comps = 0
    unmatched_green_comps = 0
    total_gt_checked = 0
    non_green_gt = 0
    green_ratios = []

    soil_ring_hues_crop: list[float] = []
    soil_ring_hues_weed: list[float] = []
    soil_ring_sats_crop: list[float] = []
    soil_ring_sats_weed: list[float] = []

    visual_panels: list[np.ndarray] = []
    kernel_close = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    for r in sample_recs:
        img = cv.imread(str(r.image_path))
        if img is None:
            continue
        img_s, sc = resize_long_edge(img, TARGET_LONG_EDGE)
        hs, ws = img_s.shape[:2]
        hsv = cv.cvtColor(img_s, cv.COLOR_BGR2HSV)
        raw_mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
        mask = cv.morphologyEx(raw_mask, cv.MORPH_CLOSE, kernel_close)
        green_ratios.append(float(np.count_nonzero(raw_mask)) / float(hs * ws))

        gt_scaled = [
            (b.x1 * sc, b.y1 * sc, b.x2 * sc, b.y2 * sc, b.cls)
            for b in r.boxes
        ]

        # Check green pixels inside each GT box + soil-ring HSV around each GT box
        soil_mask = raw_mask == 0
        for gx1, gy1, gx2, gy2, gcls in gt_scaled:
            total_gt_checked += 1
            ix1, iy1 = max(0, int(gx1)), max(0, int(gy1))
            ix2, iy2 = min(ws, int(math.ceil(gx2))), min(hs, int(math.ceil(gy2)))
            sub_m = raw_mask[iy1:iy2, ix1:ix2]
            if int(np.count_nonzero(sub_m)) < 16:
                non_green_gt += 1

            # Soil ring (expand box by 25%, take soil pixels outside inner box)
            bw = max(4.0, gx2 - gx1)
            bh = max(4.0, gy2 - gy1)
            ox1 = max(0, int(gx1 - 0.25 * bw))
            oy1 = max(0, int(gy1 - 0.25 * bh))
            ox2 = min(ws, int(math.ceil(gx2 + 0.25 * bw)))
            oy2 = min(hs, int(math.ceil(gy2 + 0.25 * bh)))
            ring = soil_mask[oy1:oy2, ox1:ox2].copy()
            ring[(iy1 - oy1) : (iy2 - oy1), (ix1 - ox1) : (ix2 - ox1)] = False
            if int(ring.sum()) >= 25:
                h_vals = hsv[oy1:oy2, ox1:ox2, 0][ring]
                s_vals = hsv[oy1:oy2, ox1:ox2, 1][ring]
                if gcls == "crop":
                    soil_ring_hues_crop.append(float(np.median(h_vals)))
                    soil_ring_sats_crop.append(float(np.median(s_vals)))
                else:
                    soil_ring_hues_weed.append(float(np.median(h_vals)))
                    soil_ring_sats_weed.append(float(np.median(s_vals)))

        # Connected components on green mask (area >= 0.1% of frame)
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        min_area = 0.001 * (hs * ws)
        unmatched_boxes = []
        for cnt in contours:
            if cv.contourArea(cnt) < min_area:
                continue
            cx, cy, cw, ch = cv.boundingRect(cnt)
            cbox = (float(cx), float(cy), float(cx + cw), float(cy + ch))
            total_green_comps += 1
            best_iou = 0.0
            for gx1, gy1, gx2, gy2, _ in gt_scaled:
                iou = box_iou(cbox, (gx1, gy1, gx2, gy2))
                if iou > best_iou:
                    best_iou = iou
            if best_iou < 0.05:
                unmatched_green_comps += 1
                unmatched_boxes.append((cx, cy, cx + cw, cy + ch))

        # Collect up to 6 visual panels (prefer mixed frames)
        is_mixed = any(g[4] == "crop" for g in gt_scaled) and any(g[4] == "weed" for g in gt_scaled)
        if save_contact_sheet and len(visual_panels) < 6 and (is_mixed or len(sample_recs) <= 6):
            vis = img_s.copy()
            for ux1, uy1, ux2, uy2 in unmatched_boxes:
                cv.rectangle(vis, (ux1, uy1), (ux2, uy2), (0, 235, 255), 1)  # yellow = unmatched green
            for gx1, gy1, gx2, gy2, gcls in gt_scaled:
                col = (0, 220, 0) if gcls == "crop" else (0, 0, 255)  # green=crop, red=weed
                cv.rectangle(vis, (int(gx1), int(gy1)), (int(gx2), int(gy2)), col, 2)
            label = f"{r.image_path.name} | GT:{len(gt_scaled)} UnmG:{len(unmatched_boxes)}"
            cv.rectangle(vis, (0, 0), (ws, 24), (20, 20, 20), -1)
            cv.putText(vis, label[:68], (6, 17), cv.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv.LINE_AA)
            visual_panels.append(cv.resize(vis, (480, 320), interpolation=cv.INTER_AREA))

    if save_contact_sheet and visual_panels:
        SAMPLE_IMG_DIR.mkdir(parents=True, exist_ok=True)
        while len(visual_panels) < 6:
            visual_panels.append(np.zeros((320, 480, 3), dtype=np.uint8))
        row1 = np.hstack(visual_panels[:3])
        row2 = np.hstack(visual_panels[3:6])
        grid = np.vstack([row1, row2])
        safe_key = re.sub(r"[^a-zA-Z0-9_-]+", "_", sample_key).strip("_")
        cv.imwrite(str(SAMPLE_IMG_DIR / f"{safe_key}.jpg"), grid, [int(cv.IMWRITE_JPEG_QUALITY), 85])

    # 2. Adjacent-frame grayscale cosine similarity (leakage check)
    # Build consecutive pairs within the same batch
    pairs = []
    for i in range(len(sorted_recs) - 1):
        if sorted_recs[i].batch == sorted_recs[i + 1].batch:
            pairs.append((sorted_recs[i], sorted_recs[i + 1]))
    if len(pairs) > ADJ_SIM_MAX_PAIRS:
        pick = sorted(rng.choice(len(pairs), size=ADJ_SIM_MAX_PAIRS, replace=False).tolist())
        pairs = [pairs[i] for i in pick]

    thumb_cache: dict[Path, np.ndarray] = {}

    def get_thumb(p: Path) -> np.ndarray | None:
        if p in thumb_cache:
            return thumb_cache[p]
        im = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
        if im is None:
            return None
        v = cv.resize(im, (64, 64), interpolation=cv.INTER_AREA).astype(np.float32).ravel()
        v -= v.mean()
        norm = float(np.linalg.norm(v))
        if norm > 1e-6:
            v /= norm
        thumb_cache[p] = v
        return v

    adj_sims: list[float] = []
    for a, b in pairs:
        va = get_thumb(a.image_path)
        vb = get_thumb(b.image_path)
        if va is not None and vb is not None:
            adj_sims.append(float(np.dot(va, vb)))

    # 3. Soil-ring HSV AUC (model-free shortcut check)
    soil_hue_auc = None
    soil_hue_diff = None
    if len(soil_ring_hues_crop) >= 10 and len(soil_ring_hues_weed) >= 10:
        y_soil = np.array([0] * len(soil_ring_hues_crop) + [1] * len(soil_ring_hues_weed))
        x_hue = np.array(soil_ring_hues_crop + soil_ring_hues_weed)
        auc_raw = float(roc_auc_score(y_soil, x_hue))
        soil_hue_auc = round(max(auc_raw, 1.0 - auc_raw), 4)
        soil_hue_diff = round(abs(float(np.median(soil_ring_hues_crop)) - float(np.median(soil_ring_hues_weed))), 2)

    return {
        "n_pixel_sampled": n_sample,
        "mean_green_ratio_pct": round(100.0 * float(np.mean(green_ratios)), 2) if green_ratios else 0.0,
        "total_green_comps": total_green_comps,
        "unmatched_green_comp_pct": round(100.0 * unmatched_green_comps / total_green_comps, 2)
        if total_green_comps > 0
        else 0.0,
        "non_green_gt_pct": round(100.0 * non_green_gt / total_gt_checked, 2) if total_gt_checked > 0 else 0.0,
        "adj_pairs_checked": len(adj_sims),
        "adj_sim_median": round(float(np.median(adj_sims)), 3) if adj_sims else None,
        "adj_sim_p90": round(float(np.percentile(adj_sims, 90)), 3) if adj_sims else None,
        "adj_sim_gt_050_pct": round(100.0 * sum(s > 0.50 for s in adj_sims) / len(adj_sims), 1)
        if adj_sims
        else None,
        "soil_ring_hue_median_diff": soil_hue_diff,
        "soil_ring_hue_auc": soil_hue_auc,
    }


def classify_structural_verdict(geom: dict, pix: dict) -> tuple[str, list[str]]:
    flags: list[str] = []
    if geom["n_mixed_frames"] < 50:
        flags.append(f"düşük karışık kare ({geom['n_mixed_frames']})")
    elif geom["n_mixed_frames"] < 100:
        flags.append(f"sınırda karışık kare ({geom['n_mixed_frames']} < 100)")
    if geom["est_pi_ms_mean_gt"] > 1000.0:
        flags.append(f"Pi 4B hız bütçesi aşımı ({geom['est_pi_ms_mean_gt']} ms > 1000 ms)")
    if geom["cross_overlap_10_pct"] > 35.0:
        flags.append(f"yüksek ekin-ot örtüşmesi ({geom['cross_overlap_10_pct']}%)")
    elif geom["any_overlap_10_pct"] > 35.0:
        flags.append(f"yüksek genel kutu örtüşmesi ({geom['any_overlap_10_pct']}%)")
    if geom["s640_lt20_pct"] > 30.0:
        flags.append(f"çok küçük kutu yoğunluğu @640px ({geom['s640_lt20_pct']}% <20px)")
    if pix["unmatched_green_comp_pct"] > 45.0:
        flags.append(f"yüksek etiketsiz yeşil alan ({pix['unmatched_green_comp_pct']}%)")
    if pix["non_green_gt_pct"] > 25.0:
        flags.append(f"yeşil maske dışı GT ({pix['non_green_gt_pct']}%)")
    if pix["soil_ring_hue_auc"] is not None and pix["soil_ring_hue_auc"] > 0.70:
        flags.append(f"toprak renk yanlılığı riski (AUC={pix['soil_ring_hue_auc']})")

    hard_fail = (
        geom["est_pi_ms_mean_gt"] > 1500.0
        or geom["cross_overlap_10_pct"] > 35.0
        or geom["n_mixed_frames"] < 50
        or geom["s640_lt20_pct"] > 45.0
    )
    if hard_fail:
        return "ELENİR", flags
    if flags:
        return "RİSKLİ", flags
    return "UYGUN", ["yapısal kriterler temiz"]


def build_markdown_report(results: dict, meta: dict) -> str:
    lines: list[str] = []
    lines.append("# Aşama 0 — Dış Veri Setleri Salt-Okunur Yapısal Denetim Raporu")
    lines.append("")
    lines.append("> **Protokol:** Sıfır model eğitimi, sıfır test erişimi, `_candidate_datasets/` üzerinde salt-okunur denetim (`seed=42`).")
    lines.append("")

    # Overall Dataset Summary Table
    lines.append("## 1. Veri Seti Geneli Özeti")
    lines.append("")
    lines.append(
        "| Veri Seti | Görüntü | Toplam Kutu | Ekin / Ot Kutu | Kare Başına Kutu (Ort / Med / P90) | "
        "Karışık Kare (`crop+weed`) | Genel Örtüşme (`IoU≥0.10`) | Ekin–Ot Örtüşme (`IoU≥0.10`) | "
        "`<20px` @640 | Tahmini Pi 4B Süre (Ort GT) |"
    )
    lines.append("| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
    for ds_name in ("ACRE", "Mendeley"):
        g = results["datasets"][ds_name]["geometry"]
        lines.append(
            f"| **{ds_name}** | {g['n_images']} | {g['n_boxes']} | "
            f"{g['n_crop_boxes']} ({g['crop_box_pct']}%) / {g['n_weed_boxes']} ({g['weed_box_pct']}%) | "
            f"{g['boxes_mean']} / {g['boxes_median']} / {g['boxes_p90']} | "
            f"{g['n_mixed_frames']} ({g['mixed_frame_pct']}%) | "
            f"{g['any_overlap_10_pct']}% | {g['cross_overlap_10_pct']}% | "
            f"{g['s640_lt20_pct']}% | **{g['est_pi_ms_mean_gt']} ms** |"
        )
    lines.append("")

    # Per-crop subset table
    lines.append("## 2. Ekin Alt Kümesi Bazında Yapısal Karşılaştırma")
    lines.append("")
    lines.append(
        "| Veri Seti / Alt Küme | Görsel | Kutu (Ort/Med/P90) | Karışık Kare | "
        "Genel Örtüşme `≥0.10` | Ekin–Ot `>0` / `≥0.10` | `<20px` @640 | "
        "Etiketsiz Yeşil* | Maske Dışı GT | Toprak Ring AUC | Tahmini Pi (ms) | Durum |"
    )
    lines.append("| :--- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |")

    for key, entry in results["subsets"].items():
        g = entry["geometry"]
        p = entry["pixel_sample"]
        verdict = entry["verdict"]
        auc_str = f"{p['soil_ring_hue_auc']:.3f}" if p["soil_ring_hue_auc"] is not None else "—"
        lines.append(
            f"| `{key}` | {g['n_images']} | {g['boxes_mean']}/{g['boxes_median']}/{g['boxes_p90']} | "
            f"{g['n_mixed_frames']} ({g['mixed_frame_pct']}%) | "
            f"{g['any_overlap_10_pct']}% | {g['cross_touch_gt0_pct']}% / {g['cross_overlap_10_pct']}% | "
            f"{g['s640_lt20_pct']}% | {p['unmatched_green_comp_pct']}% | {p['non_green_gt_pct']}% | "
            f"{auc_str} | {g['est_pi_ms_mean_gt']} | **{verdict}** |"
        )
    lines.append("")
    lines.append(
        "*Not (`Etiketsiz Yeşil`): `n=25` örneklemde ham `HSV (35–85)` bağlı bileşenlerinin (`alan ≥ %0.1`) "
        "hiçbir GT kutusuyla `IoU ≥ 0.05` kesişmeyen yüzdesidir; etiketlenmemiş bitki, gölge/kenar parçası veya kopuk yaprak içerebilir — "
        "`stage0_visual_samples/` mozaikleriyle gözle doğrulanmalıdır.*"
    )
    lines.append("")

    # Leakage & Session Structure Table
    lines.append("## 3. Ardışık Kare / Oturum Yapısı ve Sızıntı Riski")
    lines.append("")
    lines.append(
        "| Alt Küme | Oturum / Klasör | Ardışık Benzerlik (Med / P90 / `>0.50`) | "
        "Zaman Aralığı Medyan (sn) | Oturum Sayısı (`Δt>30s` / `>120s`) |"
    )
    lines.append("| :--- | ---: | :---: | ---: | :---: |")
    for key, entry in results["subsets"].items():
        g = entry["geometry"]
        p = entry["pixel_sample"]
        bi = g["burst_info"]
        sim_str = (
            f"{p['adj_sim_median']} / {p['adj_sim_p90']} / {p['adj_sim_gt_050_pct']}%"
            if p["adj_sim_median"] is not None
            else "—"
        )
        dt_str = f"{bi['median_dt_s']}" if bi else "—"
        sess_str = f"{bi['sessions_gap_30s']} / {bi['sessions_gap_120s']}" if bi else f"{g['n_batches']} batch"
        lines.append(f"| `{key}` | {g['n_batches']} | {sim_str} | {dt_str} | {sess_str} |")
    lines.append("")

    if meta["ACRE"].get("split_dictionary_batch_leakage"):
        lines.append(
            f"- **ACRE `split_dictionary.json` denetimi:** `{meta['ACRE']['split_dictionary_batch_leakage']}` "
            "(10 ardışık çekim oturumunun tamamı üç bölmeye de karışmaktadır — kullanılmamalıdır)."
        )
    lines.append("")

    # Flags per subset
    lines.append("## 4. Alt Küme Bazında Tespit Edilen Risk Bayrakları")
    lines.append("")
    for key, entry in results["subsets"].items():
        lines.append(f"- **`{key}` (`{entry['verdict']}`):** " + "; ".join(entry["flags"]))
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("[Stage 0] Loading ACRE annotations (read-only)...")
    acre_records, acre_meta = load_acre_records()
    print(f"  ACRE loaded: {len(acre_records)} images")

    print("[Stage 0] Loading Mendeley annotations (read-only)...")
    mendeley_records, mendeley_meta = load_mendeley_records()
    print(f"  Mendeley loaded: {len(mendeley_records)} images")

    results: dict = {"datasets": {}, "subsets": {}}

    # Dataset-level geometry summaries
    results["datasets"]["ACRE"] = {"geometry": compute_geometry_metrics(acre_records)}
    results["datasets"]["Mendeley"] = {"geometry": compute_geometry_metrics(mendeley_records)}

    # Per-subset full geometry + pixel sample audit
    grouped: dict[str, list[FrameRecord]] = defaultdict(list)
    for r in acre_records + mendeley_records:
        grouped[f"{r.dataset}/{r.subset}"].append(r)

    for key in sorted(grouped.keys()):
        recs = grouped[key]
        print(f"[Stage 0] Auditing subset: {key} (n={len(recs)})...")
        geom = compute_geometry_metrics(recs)
        pix = run_pixel_sample_audit(recs, key, rng, save_contact_sheet=True)
        verdict, flags = classify_structural_verdict(geom, pix)
        results["subsets"][key] = {
            "geometry": geom,
            "pixel_sample": pix,
            "verdict": verdict,
            "flags": flags,
        }

    meta = {"ACRE": acre_meta, "Mendeley": mendeley_meta, "runtime_s": round(time.perf_counter() - t0, 2)}

    json_path = OUT_DIR / "stage0_metrics.json"
    md_path = OUT_DIR / "stage0_structural_audit.md"
    json_path.write_text(json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(build_markdown_report(results, meta), encoding="utf-8")

    print(f"\n[Stage 0] Done in {meta['runtime_s']}s.")
    print(f"  Report: {md_path}")
    print(f"  JSON:   {json_path}")
    print(f"  Samples:{SAMPLE_IMG_DIR}")


if __name__ == "__main__":
    main()
