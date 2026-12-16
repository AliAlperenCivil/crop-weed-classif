#!/usr/bin/env python3
"""
Rich Classical (Non-DL) Feature Extractors for Stage 2b Multi-ROI Evaluation.

Feature Tiers (all scale-invariant and soil-leakage-guarded; NO raw pixel-area shortcuts):
  - F0 ( 9 dims): Exact production V1 (via robustness_common.extract_features_from_array)
  - F1 (21 dims): F0 + 12 leaf morphology/shape features from green mask
                  (solidity, aspect_ratio, eccentricity, circularity, extent, 7 log-Hu moments)
  - F2 (57 dims): F1 + 36 masked texture/color/vegetation features
                  (10-bin masked uniform LBP, 8+6+6 masked HSV histograms, 6 masked ExG/ExGR/NGRDI stats)

Strictly read-only w.r.t. production V1 files.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.feature import local_binary_pattern

from robustness_common import (
    FEATURE_NAMES as F0_NAMES,
    LOWER_GREEN,
    UPPER_GREEN,
    extract_features_from_array,
    verify_cv_service_parity,
)


F1_EXTRA_NAMES = [
    "solidity",
    "aspect_ratio",
    "eccentricity",
    "circularity",
    "extent",
    "hu_0",
    "hu_1",
    "hu_2",
    "hu_3",
    "hu_4",
    "hu_5",
    "hu_6",
]

F2_EXTRA_NAMES = (
    [f"lbp_u{i}" for i in range(10)]
    + [f"h_hist_{i}" for i in range(8)]
    + [f"s_hist_{i}" for i in range(6)]
    + [f"v_hist_{i}" for i in range(6)]
    + ["exg_mean", "exg_std", "exgr_mean", "exgr_std", "ngrdi_mean", "ngrdi_std"]
)

F1_NAMES = list(F0_NAMES) + F1_EXTRA_NAMES
F2_NAMES = F1_NAMES + F2_EXTRA_NAMES

assert len(F0_NAMES) == 9
assert len(F1_NAMES) == 21
assert len(F2_NAMES) == 57


def _extract_f1_extra(mask: np.ndarray) -> list[float]:
    plant_mask = mask > 0
    n_px = int(plant_mask.sum())
    if n_px < 16:
        return [0.0] * 12

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [0.0] * 12

    total_area = float(sum(cv.contourArea(c) for c in contours))
    total_perim = float(sum(cv.arcLength(c, True) for c in contours))
    all_pts = np.vstack(contours)

    hull = cv.convexHull(all_pts)
    hull_area = float(cv.contourArea(hull))
    solidity = float(np.clip(total_area / max(1.0, hull_area), 0.0, 1.0))

    (_, _), (rw, rh), _ = cv.minAreaRect(all_pts)
    long_s = max(float(rw), float(rh), 1.0)
    short_s = min(float(rw), float(rh))
    aspect_ratio = float(np.clip(short_s / long_s, 0.0, 1.0))
    rect_area = max(1.0, float(rw) * float(rh))
    extent = float(np.clip(total_area / rect_area, 0.0, 1.0))

    circularity = float(np.clip(4.0 * math.pi * total_area / (total_perim * total_perim + 1e-6), 0.0, 1.5))

    m = cv.moments(mask, binaryImage=True)
    mu20 = float(m["mu20"])
    mu02 = float(m["mu02"])
    mu11 = float(m["mu11"])
    delta = math.sqrt(max(0.0, 4.0 * mu11 * mu11 + (mu20 - mu02) * (mu20 - mu02)))
    lam1 = 0.5 * (mu20 + mu02 + delta)
    lam2 = max(0.0, 0.5 * (mu20 + mu02 - delta))
    eccentricity = float(math.sqrt(max(0.0, 1.0 - lam2 / (lam1 + 1e-9))))

    hu_raw = cv.HuMoments(m).ravel()
    hu_log = [float(-np.sign(v) * np.log10(abs(float(v)) + 1e-12)) for v in hu_raw]

    return [solidity, aspect_ratio, eccentricity, circularity, extent] + hu_log


def _extract_f2_extra(img_resized: np.ndarray, hsv: np.ndarray, gray: np.ndarray, mask: np.ndarray) -> list[float]:
    plant_mask = mask > 0
    n_px = int(plant_mask.sum())
    if n_px < 16:
        return [0.0] * 36

    # 1. Masked Uniform LBP (P=8, R=1 -> 10 uniform bins)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_vals = lbp[plant_mask]
    lbp_hist, _ = np.histogram(lbp_vals, bins=10, range=(0, 10))
    lbp_hist = (lbp_hist.astype(np.float64) / max(1, n_px)).tolist()

    # 2. Masked HSV histograms over active green ranges (zero soil contribution)
    h_vals = hsv[:, :, 0][plant_mask]
    s_vals = hsv[:, :, 1][plant_mask]
    v_vals = hsv[:, :, 2][plant_mask]
    h_hist, _ = np.histogram(h_vals, bins=8, range=(35, 86))
    s_hist, _ = np.histogram(s_vals, bins=6, range=(40, 256))
    v_hist, _ = np.histogram(v_vals, bins=6, range=(40, 256))
    h_hist = (h_hist.astype(np.float64) / max(1, n_px)).tolist()
    s_hist = (s_hist.astype(np.float64) / max(1, n_px)).tolist()
    v_hist = (v_hist.astype(np.float64) / max(1, n_px)).tolist()

    # 3. Masked Vegetation Indices (ExG, ExGR, NGRDI)
    bgr_f = img_resized[plant_mask].astype(np.float64)
    b = bgr_f[:, 0]
    g = bgr_f[:, 1]
    r = bgr_f[:, 2]
    rgb_sum = r + g + b + 1e-6
    rn = r / rgb_sum
    gn = g / rgb_sum
    bn = b / rgb_sum

    exg = 2.0 * gn - rn - bn
    exr = 1.4 * rn - gn
    exgr = exg - exr
    ngrdi = (g - r) / (g + r + 1e-6)

    veg_stats = [
        float(np.mean(exg)),
        float(np.std(exg)),
        float(np.mean(exgr)),
        float(np.std(exgr)),
        float(np.mean(ngrdi)),
        float(np.std(ngrdi)),
    ]

    return lbp_hist + h_hist + s_hist + v_hist + veg_stats


def extract_all_tiers(img: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    """Returns (F0_9d, F1_21d, F2_57d) with guaranteed exact F0 == V1 parity."""
    f0 = extract_features_from_array(img)
    img_resized = cv.resize(img, (128, 128))
    hsv = cv.cvtColor(img_resized, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(img_resized, cv.COLOR_BGR2GRAY)
    mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)

    f1_extra = _extract_f1_extra(mask)
    f2_extra = _extract_f2_extra(img_resized, hsv, gray, mask)
    f1 = f0 + f1_extra
    f2 = f1 + f2_extra
    return f0, f1, f2


def extract_f0(img: np.ndarray) -> list[float]:
    return extract_features_from_array(img)


def extract_f1(img: np.ndarray) -> list[float]:
    f0 = extract_features_from_array(img)
    img_resized = cv.resize(img, (128, 128))
    hsv = cv.cvtColor(img_resized, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    return f0 + _extract_f1_extra(mask)


def extract_f2(img: np.ndarray) -> list[float]:
    _, _, f2 = extract_all_tiers(img)
    return f2


def benchmark_feature_speed(sample_crops: list[np.ndarray], repeats: int = 3) -> dict[str, float]:
    """Measures standalone per-ROI extraction time (ms) on PC for F0, F1, F2."""
    out: dict[str, float] = {}
    for name, fn in (("F0", extract_f0), ("F1", extract_f1), ("F2", extract_f2)):
        # Warmup
        for c in sample_crops[:5]:
            fn(c)
        t0 = time.perf_counter()
        n_calls = 0
        for _ in range(repeats):
            for c in sample_crops:
                fn(c)
                n_calls += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_calls)
        out[name] = round(dt_ms, 4)
    return out


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    # 1. Synthetic green leaf on brown soil
    img = np.full((160, 160, 3), (45, 70, 110), dtype=np.uint8)
    cv.ellipse(img, (80, 80), (42, 24), 25, 0, 360, (40, 180, 50), -1)
    cv.circle(img, (95, 65), 14, (30, 165, 60), -1)
    f0, f1, f2 = extract_all_tiers(img)
    assert len(f0) == 9 and len(f1) == 21 and len(f2) == 57
    assert np.all(np.isfinite(f2)), "Non-finite values in synthetic leaf!"
    assert f0 == extract_f0(img)
    assert np.allclose(f1, extract_f1(img), atol=1e-12)
    assert np.allclose(f2, extract_f2(img), atol=1e-12)

    # 2. Empty black / non-green soil image fallback (< 16 green px)
    empty = np.full((128, 128, 3), (30, 45, 75), dtype=np.uint8)
    e0, e1, e2 = extract_all_tiers(empty)
    assert len(e0) == 9 and len(e1) == 21 and len(e2) == 57
    assert np.all(np.isfinite(e2)), "Non-finite values on empty image!"
    assert all(v == 0.0 for v in e1[9:]), "F1 fallback should be zeros on non-green image!"
    assert all(v == 0.0 for v in e2[21:]), "F2 fallback should be zeros on non-green image!"

    # 3. Random noise robustness
    noise = rng.integers(0, 256, size=(100, 120, 3), dtype=np.uint8)
    n0, n1, n2 = extract_all_tiers(noise)
    assert np.all(np.isfinite(n2)), "Non-finite values on random noise!"

    # 4. Exact production cv_service V1 parity check on real workspace sample if available
    ws = Path(r"C:\Uygulamalar\Code\FloraScan-Workspace")
    sample_dir = ws / "crop-weed-classif" / "archive" / "agri_data" / "dataset_clean" / "train" / "crop"
    if sample_dir.exists():
        imgs = sorted(sample_dir.glob("*.jpeg"))[:3]
        if imgs:
            diff = verify_cv_service_parity(imgs, ws / "FloraScan")
            assert diff == 0.0, f"V1 parity failed: {diff}"
            print(f"[Self-Test] Production cv_service V1 parity: max_abs_diff={diff:.2e} PASS")

    speed = benchmark_feature_speed([img, empty, noise] * 10, repeats=2)
    print(f"[Self-Test] Dimensions (9/21/57), finiteness, fallback: PASS | Speed (ms/ROI): {speed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        print("Use --self-test to run unit verification.")
