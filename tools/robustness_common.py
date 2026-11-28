#!/usr/bin/env python3
"""
Shared utilities for Phase 1 read-only robustness and hyperparameter diagnostics.
Contains no model training code.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score


FEATURE_NAMES = [
    "h_mean",
    "s_mean",
    "v_mean",
    "green_ratio",
    "contour_count",
    "area",
    "contrast",
    "homogeneity",
    "hog_mean",
]
BACKGROUND_FEATURE_IDX = [0, 1, 2, 6, 7, 8]
LOWER_GREEN = np.array([35, 40, 40], dtype=np.uint8)
UPPER_GREEN = np.array([85, 255, 255], dtype=np.uint8)
CONFIDENCE_THRESHOLD = 0.65
CLASS_NAMES = ["crop", "weed"]


def extract_features_from_array(img: np.ndarray) -> list[float]:
    """Exact mirror of FloraScan/backend/services/cv_service.extract_features_from_array."""
    img_resized = cv.resize(img, (128, 128))
    hsv = cv.cvtColor(img_resized, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(img_resized, cv.COLOR_BGR2GRAY)

    mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    green_ratio = float(np.count_nonzero(mask) / (128 * 128))

    plant_mask = mask > 0
    if int(plant_mask.sum()) >= 16:
        h_mean = float(np.mean(hsv[:, :, 0][plant_mask]))
        s_mean = float(np.mean(hsv[:, :, 1][plant_mask]))
        v_mean = float(np.mean(hsv[:, :, 2][plant_mask]))
    else:
        h_mean, s_mean, v_mean = 0.0, 0.0, 0.0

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
        h_mean,
        s_mean,
        v_mean,
        green_ratio,
        contour_count,
        area,
        contrast,
        homogeneity,
        hog_mean,
    ]


def verify_cv_service_parity(image_paths: list[Path], florascan_root: Path) -> float:
    """
    Parity guard: assert local extract_features_from_array matches
    FloraScan/backend/services/cv_service.extract_features_from_array bit-for-bit.
    Exits with code 3 on mismatch.
    """
    root_str = str(florascan_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from backend.services.cv_service import extract_features_from_array as srv_extract

    max_diff = 0.0
    for p in image_paths:
        img = cv.imread(str(p))
        if img is None:
            print(f"[ERROR] Unreadable image during parity guard: {p}", file=sys.stderr)
            sys.exit(3)
        v_local = np.array(extract_features_from_array(img), dtype=np.float64)
        v_srv = np.array(srv_extract(img), dtype=np.float64)
        diff = float(np.max(np.abs(v_local - v_srv)))
        max_diff = max(max_diff, diff)
        if not np.allclose(v_local, v_srv, rtol=0.0, atol=1e-12):
            print(
                f"[PARITY FAILURE] Feature mismatch on {p.name}: max_abs_diff={diff:.3e}",
                file=sys.stderr,
            )
            sys.exit(3)
    return max_diff


def green_mask(
    img_bgr: np.ndarray,
    size: tuple[int, int] | None = None,
    dilate_px: int = 0,
) -> np.ndarray:
    """Return uint8 (0/255) HSV green mask matching extract_features_from_array."""
    src = cv.resize(img_bgr, size) if size is not None else img_bgr
    hsv = cv.cvtColor(src, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
        mask = cv.dilate(mask, kernel, iterations=1)
    return mask


def load_split(dataset_dir: Path, split: str) -> tuple[list[Path], np.ndarray]:
    """Deterministically load image paths and labels (0=crop, 1=weed) using sorted(os.listdir)."""
    paths: list[Path] = []
    labels: list[int] = []
    for label, cls in enumerate(CLASS_NAMES):
        folder = dataset_dir / split / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing dataset split folder: {folder}")
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(folder / fn)
                labels.append(label)
    return paths, np.array(labels, dtype=np.int64)


def summarize(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float = CONFIDENCE_THRESHOLD,
    extra: dict | None = None,
) -> dict:
    """Compute core classification and abstention metrics from predicted probabilities."""
    y_true = np.asarray(y_true, dtype=np.int64)
    proba = np.asarray(proba, dtype=np.float64)
    y_pred = np.argmax(proba, axis=1)
    max_conf = np.max(proba, axis=1)
    unk_mask = max_conf < threshold
    conf_mask = ~unk_mask

    n_total = int(len(y_true))
    n_correct = int(np.sum(y_pred == y_true))
    n_unknown = int(np.sum(unk_mask))
    n_confident = int(np.sum(conf_mask))

    if n_confident > 0:
        conf_acc = float(accuracy_score(y_true[conf_mask], y_pred[conf_mask]))
    else:
        conf_acc = None

    pred_crop = int(np.sum(conf_mask & (y_pred == 0)))
    pred_weed = int(np.sum(conf_mask & (y_pred == 1)))

    res = {
        "n_total": n_total,
        "n_correct": n_correct,
        "raw_acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "crop_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "weed_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "unknown_rate": float(n_unknown / n_total) if n_total > 0 else 0.0,
        "n_unknown": n_unknown,
        "n_confident": n_confident,
        "confident_acc": conf_acc,
        "pred_counts": {
            "crop": pred_crop,
            "weed": pred_weed,
            "unknown": n_unknown,
        },
    }
    if extra:
        res.update(extra)
    return res
