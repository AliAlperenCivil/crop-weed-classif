#!/usr/bin/env python3
"""
Feature extraction variants for the Phase 1 soil-shortcut A/B experiment:
  - V0: Current whole-frame 9 features (exact mirror of cv_service.py)
  - V1: Color (H, S, V) computed only inside green mask; GLCM & HOG whole-frame
  - V2: Color + 4-dir GLCM (background=0 excluded) + HOG all computed inside plant mask

All 3 variants output the exact same 9-element vector ordering:
  [h_mean, s_mean, v_mean, green_ratio, contour_count, area, contrast, homogeneity, hog_mean]
"""

from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog

from robustness_common import (
    LOWER_GREEN,
    UPPER_GREEN,
    extract_features_from_array as extract_v1_prod,
    verify_cv_service_parity,
)


MIN_MASK_PX = 16


def extract_v0(img_bgr: np.ndarray) -> list[float]:
    """V0 (Legacy baseline): Whole-frame HSV color + 4-dir GLCM + HOG."""
    resized = cv.resize(img_bgr, (128, 128))
    hsv = cv.cvtColor(resized, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(resized, cv.COLOR_BGR2GRAY)

    h_mean = float(np.mean(hsv[:, :, 0]))
    s_mean = float(np.mean(hsv[:, :, 1]))
    v_mean = float(np.mean(hsv[:, :, 2]))

    mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    green_ratio = float(np.count_nonzero(mask) / (128 * 128))

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contour_count = float(len(contours))
    area = float(sum(cv.contourArea(c) for c in contours))

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    contrast = float(np.mean(graycoprops(glcm, "contrast")))
    homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))

    hog_feat = hog(
        gray,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    hog_mean = float(np.mean(hog_feat))

    return [
        h_mean, s_mean, v_mean, green_ratio,
        contour_count, area, contrast, homogeneity, hog_mean,
    ]


def _prep(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    resized = cv.resize(img_bgr, (128, 128))
    hsv = cv.cvtColor(resized, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(resized, cv.COLOR_BGR2GRAY)
    mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    return hsv, gray, mask


def _masked_color(hsv: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    m = mask > 0
    if int(m.sum()) < MIN_MASK_PX:
        return 0.0, 0.0, 0.0
    # Green HSV Hue is strictly within [35, 85], so linear mean has no circular wrap-around
    return (
        float(hsv[:, :, 0][m].mean()),
        float(hsv[:, :, 1][m].mean()),
        float(hsv[:, :, 2][m].mean()),
    )


def _masked_glcm(gray: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """
    Reserve gray level 0 for background (mask==0) and clamp plant pixels to [1, 255].
    Drop row 0 and col 0 from the unnormalized co-occurrence matrix so only plant-plant
    neighbor pairs contribute, then normalize per valid angle.
    """
    m = mask > 0
    if int(m.sum()) < MIN_MASK_PX:
        return 0.0, 0.0
    g = np.where(m, np.clip(gray, 1, 255), 0).astype(np.uint8)
    P = graycomatrix(
        g,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=False,
    )
    P_sub = P[1:, 1:, :, :].astype(np.float64)
    sums = P_sub.sum(axis=(0, 1), keepdims=True)
    valid = sums[0, 0, 0, :] > 0
    if not np.any(valid):
        return 0.0, 0.0
    P_norm = P_sub[:, :, :, valid] / sums[:, :, :, valid]
    contrast = float(np.mean(graycoprops(P_norm, "contrast")))
    homogeneity = float(np.mean(graycoprops(P_norm, "homogeneity")))
    return contrast, homogeneity


def _masked_hog(gray: np.ndarray, mask: np.ndarray) -> float:
    """
    Fill background pixels with plant mean gray intensity to suppress soil texture while
    retaining plant silhouette; average HOG block descriptors only over blocks touching mask.
    """
    m = mask > 0
    if int(m.sum()) < MIN_MASK_PX:
        return 0.0
    fill_val = int(round(float(gray[m].mean())))
    g = np.where(m, gray, fill_val).astype(np.uint8)
    H = hog(
        g,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=False,
    )  # shape (7, 7, 2, 2, 9)
    sel = np.zeros((7, 7), dtype=bool)
    for r in range(7):
        for c in range(7):
            if np.any(m[r * 16 : r * 16 + 32, c * 16 : c * 16 + 32]):
                sel[r, c] = True
    return float(H[sel].mean()) if np.any(sel) else 0.0


def extract_v1(img_bgr: np.ndarray) -> list[float]:
    """V1: Plant-masked HSV color; whole-frame GLCM and HOG (same as V0)."""
    f = list(extract_v0(img_bgr))
    hsv, _, mask = _prep(img_bgr)
    f[0], f[1], f[2] = _masked_color(hsv, mask)
    return f


def extract_v2(img_bgr: np.ndarray) -> list[float]:
    """V2: Plant-masked HSV color + plant-masked 4-dir GLCM + plant-masked HOG."""
    f = list(extract_v0(img_bgr))
    hsv, gray, mask = _prep(img_bgr)
    f[0], f[1], f[2] = _masked_color(hsv, mask)
    f[6], f[7] = _masked_glcm(gray, mask)
    f[8] = _masked_hog(gray, mask)
    return f


EXTRACTORS = {
    "V0": extract_v0,
    "V1": extract_v1,
    "V2": extract_v2,
}


def run_self_checks(test_paths: list[Path], florascan_root: Path) -> dict:
    """
    Step 0 mandatory guards:
      1) V0 bit-for-bit parity vs FloraScan/backend/services/cv_service.py on all 57 test images.
      2) D4 (rotation/flip) invariance on synthetic asymmetric plant image for V0, V1, V2.
      3) Empty-mask fallback check on pure brown soil image.
    """
    parity_diff = verify_cv_service_parity(test_paths, florascan_root)

    # Synthetic asymmetric 128x128 plant-on-soil image
    rng = np.random.default_rng(77)
    synth = rng.integers(50, 150, size=(128, 128, 3), dtype=np.uint8)
    # Brownish soil tint + asymmetric green leaves
    synth[:, :, 0] = np.clip(synth[:, :, 0].astype(np.int32) - 25, 0, 255).astype(np.uint8)
    cv.ellipse(synth, (48, 66), (26, 13), 20, 0, 360, (32, 172, 46), -1)
    cv.circle(synth, (84, 42), 11, (28, 158, 42), -1)

    d4_transforms = [
        np.rot90(synth, 1),
        np.rot90(synth, 2),
        np.rot90(synth, 3),
        np.fliplr(synth),
        np.flipud(synth),
        np.rot90(np.fliplr(synth), 1),
        np.rot90(np.fliplr(synth), 3),
    ]

    d4_report: dict[str, dict] = {}
    for vname, fn in EXTRACTORS.items():
        base = np.array(fn(synth), dtype=np.float64)
        assert len(base) == 9 and np.all(np.isfinite(base)), f"{vname} non-finite output"
        max_cg_diff = 0.0
        max_hog_rel = 0.0
        for tf in d4_transforms:
            vec = np.array(fn(np.ascontiguousarray(tf)), dtype=np.float64)
            # Color (0,1,2), green_ratio (3), GLCM (6,7) must be exact under D4
            cg_diff = float(np.max(np.abs(vec[[0, 1, 2, 3, 6, 7]] - base[[0, 1, 2, 3, 6, 7]])))
            max_cg_diff = max(max_cg_diff, cg_diff)
            assert cg_diff <= 1e-9, f"D4 color/GLCM invariance failed for {vname}: diff={cg_diff}"
            hog_rel = abs(vec[8] - base[8]) / (abs(base[8]) + 1e-12)
            max_hog_rel = max(max_hog_rel, hog_rel)
            assert hog_rel <= 0.05, f"D4 HOG tolerance (>5%) exceeded for {vname}: rel={hog_rel:.4f}"
        d4_report[vname] = {"max_color_glcm_diff": max_cg_diff, "max_hog_rel_diff": max_hog_rel}

    # Empty-mask fallback check (pure brown soil, zero green pixels)
    soil_only = np.full((128, 128, 3), (70, 95, 130), dtype=np.uint8)
    for vname in ("V1", "V2"):
        vec = EXTRACTORS[vname](soil_only)
        assert len(vec) == 9 and all(np.isfinite(x) for x in vec), f"Non-finite on empty mask ({vname})"
        assert vec[0] == 0.0 and vec[1] == 0.0 and vec[2] == 0.0, f"Expected 0.0 color on empty mask ({vname})"
        assert vec[3] == 0.0 and vec[4] == 0.0 and vec[5] == 0.0
        if vname == "V2":
            assert vec[6] == 0.0 and vec[7] == 0.0 and vec[8] == 0.0, f"Expected 0.0 GLCM/HOG on empty mask (V2)"

    return {
        "parity_max_abs_diff": parity_diff,
        "d4_invariance": d4_report,
        "empty_mask_fallback": "PASS",
    }
