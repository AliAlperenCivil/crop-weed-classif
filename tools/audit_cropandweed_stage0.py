#!/usr/bin/env python3
"""
Stage 0 (Read-Only, Model-Free): Structural Quality Audit for CropAndWeed (WACV 2023)
using official bboxes/, params/, and datasets.py (8,034 images, zero image download).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


WORKSPACE_ROOT = Path(r"C:\Uygulamalar\Code\FloraScan-Workspace")
CNW_ROOT = WORKSPACE_ROOT / "_candidate_datasets" / "CropAndWeed_stage0"
OUT_DIR = WORKSPACE_ROOT / "crop-weed-classif" / "reports" / "external_multi_roi"

PI_MS_PER_ROI = 85.89
TARGET_LONG_EDGE = 640

# Official CropsOrWeed9 & CropOrWeed2 mappings from datasets.py
CROP_GROUPS: dict[str, set[int]] = {
    "Maize": {1, 2, 3, 4, 5, 6},
    "Sugar beet": {7, 8, 9, 10, 11, 12},
    "Soy": {94},
    "Sunflower": {24},
    "Potato": {18},
    "Pea": {13},
    "Bean": {26, 27},
    "Pumpkin": {15},
}
ALL_CROP_IDS = set().union(*CROP_GROUPS.values())
WEED_IDS = {
    31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86, 32, 29, 33, 37, 49, 30, 44, 66,
    87, 89, 91, 61, 79, 34, 41, 52, 35, 36, 78, 38, 39, 71, 72, 88, 42, 45, 70,
    47, 51, 54, 58, 60, 80, 83, 96, 22, 63, 85, 56, 57, 64, 77, 50, 59, 67, 76,
}


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str  # "crop" or "weed"
    crop_name: str  # "" for weed, else crop group name


@dataclass
class Frame:
    stem: str
    rec_set: str  # "ave" or "vwg"
    session: str
    width: int
    height: int
    moisture: int
    soil: int
    lighting: int
    separability: int  # 0=easy, 1=medium, 2=hard
    boxes: list[Box]
    unmapped_boxes: int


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


def load_frames() -> list[Frame]:
    bbox_dir = CNW_ROOT / "bboxes"
    param_dir = CNW_ROOT / "params"
    label_dir = CNW_ROOT / "labelIds"

    # Check actual image dimensions from labelIds headers (sample 50 fast)
    label_files = sorted(label_dir.glob("*.png"))
    default_w, default_h = 1920, 1088
    if label_files:
        sizes = set()
        for lf in label_files[:50]:
            with Image.open(lf) as im:
                sizes.add(im.size)
        if len(sizes) == 1:
            default_w, default_h = next(iter(sizes))
        print(f"  Sampled labelIds dimensions: {sizes}")

    id_to_crop: dict[int, str] = {}
    for cname, ids in CROP_GROUPS.items():
        for cid in ids:
            id_to_crop[cid] = cname

    frames: list[Frame] = []
    for bf in sorted(bbox_dir.glob("*.csv")):
        stem = bf.stem
        parts = stem.split("-")
        rec_set = parts[0] if len(parts) >= 3 else "unk"
        session = f"{parts[0]}-{parts[1]}" if len(parts) >= 2 else stem

        # Read params
        moisture = soil = lighting = separability = -1
        pf = param_dir / f"{stem}.csv"
        if pf.exists():
            lines = pf.read_text(encoding="utf-8").strip().splitlines()
            if len(lines) >= 2:
                vals = [int(x.strip()) for x in lines[1].split(",")]
                if len(vals) >= 4:
                    moisture, soil, lighting, separability = vals[:4]

        # Read bboxes
        boxes: list[Box] = []
        unmapped = 0
        raw = bf.read_text(encoding="utf-8").strip()
        if raw:
            for row in csv.reader(raw.splitlines()):
                if len(row) < 5:
                    continue
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                lid = int(float(row[4]))
                if lid in id_to_crop:
                    boxes.append(Box(x1, y1, x2, y2, "crop", id_to_crop[lid]))
                elif lid in WEED_IDS:
                    boxes.append(Box(x1, y1, x2, y2, "weed", ""))
                else:
                    unmapped += 1

        frames.append(
            Frame(
                stem=stem,
                rec_set=rec_set,
                session=session,
                width=default_w,
                height=default_h,
                moisture=moisture,
                soil=soil,
                lighting=lighting,
                separability=separability,
                boxes=boxes,
                unmapped_boxes=unmapped,
            )
        )
    return frames


def summarize(frames: list[Frame]) -> dict:
    n = len(frames)
    if n == 0:
        return {"n_images": 0}

    box_counts = []
    n_crop = 0
    n_weed = 0
    n_unmapped = 0
    n_mixed = 0
    n_easy = 0
    any_ov_10 = 0
    cross_touch_0 = 0
    cross_ov_10 = 0
    s640_lt20 = 0
    s640_lt32 = 0
    sessions = set()
    sep_counts = defaultdict(int)
    ave_count = 0

    for fr in frames:
        sessions.add(fr.session)
        sep_counts[fr.separability] += 1
        if fr.separability == 0:
            n_easy += 1
        if fr.rec_set == "ave":
            ave_count += 1
        n_unmapped += fr.unmapped_boxes

        nb = len(fr.boxes)
        box_counts.append(nb)
        has_c = any(b.cls == "crop" for b in fr.boxes)
        has_w = any(b.cls == "weed" for b in fr.boxes)
        if has_c and has_w:
            n_mixed += 1

        sc = TARGET_LONG_EDGE / float(max(fr.width, fr.height))
        coords = [(b.x1, b.y1, b.x2, b.y2) for b in fr.boxes]
        for i, b in enumerate(fr.boxes):
            if b.cls == "crop":
                n_crop += 1
            else:
                n_weed += 1
            min_side_s = min(max(0.0, b.x2 - b.x1), max(0.0, b.y2 - b.y1)) * sc
            if min_side_s < 20.0:
                s640_lt20 += 1
            if min_side_s < 32.0:
                s640_lt32 += 1

            max_any = 0.0
            max_cross = 0.0
            for j, b2 in enumerate(fr.boxes):
                if i == j:
                    continue
                iou = box_iou(coords[i], coords[j])
                if iou > max_any:
                    max_any = iou
                if b.cls != b2.cls and iou > max_cross:
                    max_cross = iou
            if max_any >= 0.10:
                any_ov_10 += 1
            if max_cross > 0.0:
                cross_touch_0 += 1
            if max_cross >= 0.10:
                cross_ov_10 += 1

    total_b = n_crop + n_weed
    arr = np.array(box_counts, dtype=float)
    mean_b = float(np.mean(arr))
    med_b = float(np.median(arr))
    p90_b = float(np.percentile(arr, 90))

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den > 0 else 0.0

    return {
        "n_images": n,
        "n_ave": ave_count,
        "n_sessions": len(sessions),
        "n_boxes": total_b,
        "n_unmapped_boxes": n_unmapped,
        "n_crop_boxes": n_crop,
        "n_weed_boxes": n_weed,
        "crop_box_pct": pct(n_crop, total_b),
        "weed_box_pct": pct(n_weed, total_b),
        "boxes_mean": round(mean_b, 2),
        "boxes_median": round(med_b, 1),
        "boxes_p90": round(p90_b, 1),
        "boxes_max": int(np.max(arr)),
        "n_mixed_frames": n_mixed,
        "mixed_frame_pct": pct(n_mixed, n),
        "n_easy_sep0": n_easy,
        "easy_sep0_pct": pct(n_easy, n),
        "any_overlap_10_pct": pct(any_ov_10, total_b),
        "cross_touch_gt0_pct": pct(cross_touch_0, total_b),
        "cross_overlap_10_pct": pct(cross_ov_10, total_b),
        "s640_lt20_pct": pct(s640_lt20, total_b),
        "s640_lt32_pct": pct(s640_lt32, total_b),
        "est_pi_ms_mean_gt": round(mean_b * PI_MS_PER_ROI, 1),
        "est_pi_ms_p90_gt": round(p90_b * PI_MS_PER_ROI, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[CropAndWeed Stage 0] Loading 8,034 annotation CSVs...")
    frames = load_frames()
    print(f"  Loaded {len(frames)} frames.")

    report: dict = {"overall": {}, "by_crop_all": {}, "by_crop_easy_sep0": {}, "by_crop_ave_easy": {}}

    report["overall"]["ALL_8034"] = summarize(frames)
    report["overall"]["Application_ave"] = summarize([f for f in frames if f.rec_set == "ave"])
    report["overall"]["Experimental_vwg"] = summarize([f for f in frames if f.rec_set == "vwg"])
    report["overall"]["ALL_sep0_easy"] = summarize([f for f in frames if f.separability == 0])
    report["overall"]["AVE_sep0_easy"] = summarize([f for f in frames if f.rec_set == "ave" and f.separability == 0])

    # Per dominant crop (frames where that crop is the ONLY mapped crop present)
    for cname in CROP_GROUPS.keys():
        crop_frames = [
            f
            for f in frames
            if any(b.crop_name == cname for b in f.boxes)
            and all(b.cls == "weed" or b.crop_name == cname for b in f.boxes)
        ]
        report["by_crop_all"][cname] = summarize(crop_frames)
        report["by_crop_easy_sep0"][cname] = summarize([f for f in crop_frames if f.separability == 0])
        report["by_crop_ave_easy"][cname] = summarize(
            [f for f in crop_frames if f.rec_set == "ave" and f.separability == 0]
        )

    runtime_s = round(time.perf_counter() - t0, 2)
    report["runtime_s"] = runtime_s

    # Write JSON
    json_path = OUT_DIR / "stage0_cropandweed_metrics.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write Markdown
    lines: list[str] = [
        "# Aşama 0 (Ek Aday) — CropAndWeed (WACV 2023) Salt-Okunur Yapısal Denetim",
        "",
        "> **Protokol:** Yalnızca resmi `cropandweed_annotations.tar` (`8.034` CSV + `params/` metadata, görsel indirmeden, sıfır model eğitimi).",
        "",
        "## 1. Genel ve Bölme Özeti",
        "",
        "| Alt Küme | Görsel | Oturum | Toplam Kutu | Ekin / Ot (%) | Kutu (Ort/Med/P90) | Karışık Kare (`crop+weed`) | `sep=0` (Kolay) | Genel Örtüşme `≥0.10` | Ekin–Ot `>0` / `≥0.10` | `<20px` @640 | Tahmini Pi (ms) |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]

    def fmt_row(label: str, s: dict) -> str:
        if s.get("n_images", 0) == 0:
            return f"| `{label}` | 0 | — | — | — | — | — | — | — | — | — | — |"
        return (
            f"| `{label}` | {s['n_images']} | {s['n_sessions']} | {s['n_boxes']} | "
            f"{s['crop_box_pct']}% / {s['weed_box_pct']}% | "
            f"{s['boxes_mean']}/{s['boxes_median']}/{s['boxes_p90']} | "
            f"{s['n_mixed_frames']} ({s['mixed_frame_pct']}%) | "
            f"{s['n_easy_sep0']} ({s['easy_sep0_pct']}%) | "
            f"{s['any_overlap_10_pct']}% | {s['cross_touch_gt0_pct']}% / {s['cross_overlap_10_pct']}% | "
            f"{s['s640_lt20_pct']}% | **{s['est_pi_ms_mean_gt']}** |"
        )

    for k, s in report["overall"].items():
        lines.append(fmt_row(k, s))

    lines.extend([
        "",
        "## 2. Tek-Ekin Alt Kümeleri (Tüm Zorluklar — Yalnızca O Ekin + Otlar)",
        "",
        "| Hedef Ekin | Görsel | Oturum | Toplam Kutu | Ekin / Ot (%) | Kutu (Ort/Med/P90) | Karışık Kare | `sep=0` | Genel Örtüşme `≥0.10` | Ekin–Ot `>0` / `≥0.10` | `<20px` @640 | Tahmini Pi (ms) |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ])
    for cname, s in report["by_crop_all"].items():
        lines.append(fmt_row(cname, s))

    lines.extend([
        "",
        "## 3. Tek-Ekin × Yalnızca `separability == 0` (Kolay Ayrılabilir) Alt Kümeleri",
        "",
        "| Hedef Ekin (`sep=0`) | Görsel | Oturum | Toplam Kutu | Ekin / Ot (%) | Kutu (Ort/Med/P90) | Karışık Kare | `sep=0` | Genel Örtüşme `≥0.10` | Ekin–Ot `>0` / `≥0.10` | `<20px` @640 | Tahmini Pi (ms) |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ])
    for cname, s in report["by_crop_easy_sep0"].items():
        lines.append(fmt_row(cname, s))

    lines.extend([
        "",
        "## 4. Gerçek Ticari Tarla (`ave`) × `separability == 0` Alt Kümeleri",
        "",
        "| Hedef Ekin (`ave + sep=0`) | Görsel | Oturum | Toplam Kutu | Ekin / Ot (%) | Kutu (Ort/Med/P90) | Karışık Kare | `sep=0` | Genel Örtüşme `≥0.10` | Ekin–Ot `>0` / `≥0.10` | `<20px` @640 | Tahmini Pi (ms) |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ])
    for cname, s in report["by_crop_ave_easy"].items():
        lines.append(fmt_row(cname, s))

    md_path = OUT_DIR / "stage0_cropandweed_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[CropAndWeed Stage 0] Done in {runtime_s}s -> {md_path}")


if __name__ == "__main__":
    main()
