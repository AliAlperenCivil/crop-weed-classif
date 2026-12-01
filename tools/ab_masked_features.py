#!/usr/bin/env python3
"""
Phase 1 (Read-Only): Masked-Feature A/B Experiment (V0 vs V1 vs V2) + Fold-Internal Augmentation.

Evaluates V0 (whole-frame), V1 (plant-masked color), and V2 (fully plant-masked color+GLCM+HOG) on:
  1) Internal performance: 10x5 Repeated Stratified CV (281 imgs) + 224/57 train/test for 4 models
  2) Soil-Hue counterfactual stress test (+12, -12, class-swap with green-mask protection)
  3) Probes: b2 plant-removed probe (200 perms) + within-class soil-Hue regression R^2 probe
  4) Fold-internal photometric augmentation (K=4, train folds only, zero leakage) for V1 & V2

Does NOT modify any production code, model file, or dataset directory.
"""

from __future__ import annotations

import argparse
import json
import math
import zlib
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import (
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    permutation_test_score,
)
from sklearn.svm import SVC

from feature_variants import EXTRACTORS, run_self_checks
from hyperparam_sensitivity import nadeau_bengio_paired_test
from robustness_common import (
    BACKGROUND_FEATURE_IDX,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    green_mask,
    load_split,
    summarize,
)
from stress_test_robustness import perturb_remove_plant, perturb_zoom_in, perturb_zoom_out


def make_models(seed: int = 42) -> dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale"),
    }


def compute_soil_hue_median(img_bgr: np.ndarray) -> float:
    """
    Circular mean Hue of soil pixels (M==0) in OpenCV Hue units [-90, +90),
    continuous across 0/180 (red-brown/grey soil) so no wrap-around outlier occurs.
    """
    small = cv.resize(img_bgr, (128, 128))
    soil = green_mask(small, dilate_px=3) == 0
    hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
    if np.any(soil):
        angles = hsv[:, :, 0][soil].astype(np.float64) * (2.0 * np.pi / 180.0)
        mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
        return mean_angle * (180.0 / (2.0 * np.pi))
    return 0.0


def load_or_extract_clean_features(
    train_paths: list[Path],
    test_paths: list[Path],
    cache_file: Path,
) -> dict[str, np.ndarray]:
    if cache_file.is_file():
        data = dict(np.load(cache_file))
        if len(data["V0_train"]) == len(train_paths) and len(data["V0_test"]) == len(test_paths):
            print(f"[INFO] Loaded cached V0/V1/V2 features from {cache_file}")
            return data

    print("[INFO] Extracting V0/V1/V2 features and soil Hue medians for 281 dataset_clean images...")
    out: dict[str, np.ndarray] = {}
    for split_name, paths in (("train", train_paths), ("test", test_paths)):
        imgs = [cv.imread(str(p)) for p in paths]
        for vname, fn in EXTRACTORS.items():
            out[f"{vname}_{split_name}"] = np.array([fn(im) for im in imgs], dtype=np.float64)
        out[f"soil_h_{split_name}"] = np.array([compute_soil_hue_median(im) for im in imgs], dtype=np.float64)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, **out)
    print(f"[INFO] Saved feature cache to {cache_file}")
    return out


# ---------------------------------------------------------------------------
# Step 1: 10x5 Repeated Stratified CV (Train-Only, 224 imgs) + 224/57 holdout
# ---------------------------------------------------------------------------

def _eval_threshold_sweep_train_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: list,
    seed: int,
    thresholds: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85),
) -> list[dict]:
    """Evaluate confidence thresholds strictly on 224-train out-of-fold probabilities (zero test leakage)."""
    y_true_all, proba_all = [], []
    for tr_idx, va_idx in splits:
        clf = make_models(seed)["Random Forest"]
        clf.fit(X_train[tr_idx], y_train[tr_idx])
        y_true_all.append(y_train[va_idx])
        proba_all.append(clf.predict_proba(X_train[va_idx]))

    yt = np.concatenate(y_true_all)
    pr = np.concatenate(proba_all)
    pred = np.argmax(pr, axis=1)
    conf = np.max(pr, axis=1)
    n_crop = int(np.sum(yt == 0))
    n_weed = int(np.sum(yt == 1))

    rows = []
    for thr in thresholds:
        unk = conf < thr
        cm = ~unk
        n_conf = int(np.sum(cm))
        cacc = float(np.mean(pred[cm] == yt[cm])) if n_conf > 0 else float("nan")
        crop_fp = int(np.sum((yt == 0) & (pred == 1) & cm))
        conf_weed_tp = int(np.sum((yt == 1) & (pred == 1) & cm))
        rows.append(
            {
                "threshold": float(thr),
                "n_total_oof": int(len(yt)),
                "n_confident": n_conf,
                "unknown_rate": float(np.mean(unk)),
                "confident_acc": cacc,
                "crop_fp_count": crop_fp,
                "crop_fp_rate": float(crop_fp / n_crop) if n_crop else 0.0,
                "confident_weed_recall": float(conf_weed_tp / n_weed) if n_weed else 0.0,
            }
        )
    return rows

def _eval_model_cv(model_name: str, X_all: np.ndarray, y_all: np.ndarray, splits: list, seed: int) -> dict:
    fold_acc, fold_bal, fold_f1, fold_cr, fold_wr, fold_unk, fold_cacc = [], [], [], [], [], [], []
    for tr_idx, va_idx in splits:
        clf = make_models(seed)[model_name]
        clf.fit(X_all[tr_idx], y_all[tr_idx])
        y_va = y_all[va_idx]
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X_all[va_idx])
            y_pred = np.argmax(proba, axis=1)
            max_c = np.max(proba, axis=1)
            unk = max_c < CONFIDENCE_THRESHOLD
            conf = ~unk
            fold_unk.append(float(np.mean(unk)))
            fold_cacc.append(float(accuracy_score(y_va[conf], y_pred[conf])) if np.any(conf) else float("nan"))
        else:
            y_pred = clf.predict(X_all[va_idx])
            fold_unk.append(float("nan"))
            fold_cacc.append(float("nan"))

        fold_acc.append(float(accuracy_score(y_va, y_pred)))
        fold_bal.append(float(balanced_accuracy_score(y_va, y_pred)))
        fold_f1.append(float(f1_score(y_va, y_pred, average="macro", zero_division=0)))
        fold_cr.append(float(recall_score(y_va, y_pred, pos_label=0, zero_division=0)))
        fold_wr.append(float(recall_score(y_va, y_pred, pos_label=1, zero_division=0)))

    return {
        "folds": {
            "acc": np.array(fold_acc),
            "bal_acc": np.array(fold_bal),
            "macro_f1": np.array(fold_f1),
            "crop_recall": np.array(fold_cr),
            "weed_recall": np.array(fold_wr),
            "unknown_rate": np.array(fold_unk),
            "confident_acc": np.array(fold_cacc),
        },
        "summary": {
            "cv_acc_mean": float(np.mean(fold_acc)),
            "cv_acc_std": float(np.std(fold_acc)),
            "cv_bal_acc_mean": float(np.mean(fold_bal)),
            "cv_macro_f1_mean": float(np.mean(fold_f1)),
            "cv_macro_f1_std": float(np.std(fold_f1)),
            "cv_crop_recall_mean": float(np.mean(fold_cr)),
            "cv_weed_recall_mean": float(np.mean(fold_wr)),
            "cv_unknown_rate_mean": None if np.all(np.isnan(fold_unk)) else float(np.nanmean(fold_unk)),
            "cv_confident_acc_mean": None if np.all(np.isnan(fold_cacc)) else float(np.nanmean(fold_cacc)),
        },
    }


def _eval_model_holdout(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> dict:
    clf = make_models(seed)[model_name]
    clf.fit(X_train, y_train)
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_test)
        return summarize(y_test, proba, threshold=CONFIDENCE_THRESHOLD)
    y_pred = clf.predict(X_test)
    return {
        "n_total": int(len(y_test)),
        "n_correct": int(np.sum(y_pred == y_test)),
        "raw_acc": float(accuracy_score(y_test, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "crop_recall": float(recall_score(y_test, y_pred, pos_label=0, zero_division=0)),
        "weed_recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "unknown_rate": None,
        "confident_acc": None,
    }


# ---------------------------------------------------------------------------
# Step 2: Soil Hue Counterfactual Stress Test (with green-mask protection)
# ---------------------------------------------------------------------------

def perturb_soil_hue(img_bgr: np.ndarray, delta_h: int) -> tuple[np.ndarray, float]:
    """
    Shift Hue of soil pixels (dilate(mask, 6)==0) by delta_h (OpenCV 0..179 units),
    clamping S<=18 on any shifted soil pixel near the green HSV range ([28..92])
    so uint8 HSV->BGR->resize(128x128)->HSV round-trip never leaks soil into mask>0.
    Plant pixels (dilate(mask, 6)>0) are copied bit-for-bit from img_bgr.
    """
    mask_dil = green_mask(img_bgr, dilate_px=6)
    soil = mask_dil == 0
    hsv = cv.cvtColor(img_bgr, cv.COLOR_BGR2HSV).astype(np.int32)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    h_new = h.copy()
    s_new = s.copy()
    h_new[soil] = (h[soil] + delta_h) % 180

    # Wide safety margin on H [28..92] and S -> 18 prevents uint8/resize leakage into S>=40
    leaked = soil & (h_new >= 28) & (h_new <= 92) & (s_new >= 19)
    s_new[leaked] = 18
    clamped_frac = float(np.sum(leaked) / max(1, int(np.sum(soil))))

    hsv_out = np.stack([h_new, s_new, v], axis=-1).astype(np.uint8)
    shifted_bgr = cv.cvtColor(hsv_out, cv.COLOR_HSV2BGR)
    out = np.where(mask_dil[..., None] > 0, img_bgr, shifted_bgr)
    return out, clamped_frac


def run_soil_hue_stress(
    feats: dict[str, np.ndarray],
    y_train: np.ndarray,
    test_paths: list[Path],
    y_test: np.ndarray,
    examples_dir: Path,
    seed: int,
) -> dict:
    test_imgs = [cv.imread(str(p)) for p in test_paths]

    # Pre-generate perturbed test images for the 3 Hue scenarios
    scen_imgs: dict[str, list[np.ndarray]] = {"baseline": test_imgs}
    scen_clamped: dict[str, float] = {"baseline": 0.0}
    for name, fn in (
        ("hue_+12", lambda im, y: perturb_soil_hue(im, +12)),
        ("hue_-12", lambda im, y: perturb_soil_hue(im, -12)),
        ("hue_class_swap", lambda im, y: perturb_soil_hue(im, +26 if int(y) == 0 else -26)),
    ):
        imgs_out, cl_list = [], []
        for im, yv in zip(test_imgs, y_test):
            pim, cf = fn(im, yv)
            imgs_out.append(pim)
            cl_list.append(cf)
        scen_imgs[name] = imgs_out
        scen_clamped[name] = float(np.mean(cl_list))

    # Save visual examples (2 crop + 1 weed)
    examples_dir.mkdir(parents=True, exist_ok=True)
    crop_idxs = [i for i, yv in enumerate(y_test) if yv == 0]
    weed_idxs = [i for i, yv in enumerate(y_test) if yv == 1]
    sample_idxs = [crop_idxs[0], crop_idxs[len(crop_idxs) // 2], weed_idxs[0]]
    fig, axes = plt.subplots(len(sample_idxs), 4, figsize=(13, 3.2 * len(sample_idxs)))
    col_names = ["baseline", "hue_+12", "hue_-12", "hue_class_swap"]
    for r, idx in enumerate(sample_idxs):
        cls_name = CLASS_NAMES[int(y_test[idx])]
        for c, cname in enumerate(col_names):
            im = scen_imgs[cname][idx]
            axes[r, c].imshow(cv.cvtColor(cv.resize(im, (224, 224)), cv.COLOR_BGR2RGB))
            title = f"{test_paths[idx].name} ({cls_name})\n{cname}" if c == 0 else cname
            axes[r, c].set_title(title, fontsize=8)
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(examples_dir / "soil_hue_examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    results: dict[str, dict] = {}
    for vname, fn in EXTRACTORS.items():
        rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed, n_jobs=1)
        rf.fit(feats[f"{vname}_train"], y_train)
        base_X = feats[f"{vname}_test"]
        base_proba = rf.predict_proba(base_X)
        base_pred = np.argmax(base_proba, axis=1)
        base_true_p = base_proba[np.arange(len(y_test)), y_test]
        base_gr = base_X[:, 3]

        v_res: dict[str, dict] = {}
        for cname in col_names:
            if cname == "baseline":
                X_sc = base_X
                proba = base_proba
            else:
                X_sc = np.array([fn(im) for im in scen_imgs[cname]], dtype=np.float64)
                proba = rf.predict_proba(X_sc)
            pred = np.argmax(proba, axis=1)
            true_p = proba[np.arange(len(y_test)), y_test]
            d_gr = np.abs(X_sc[:, 3] - base_gr)
            v_res[cname] = summarize(
                y_test,
                proba,
                threshold=CONFIDENCE_THRESHOLD,
                extra={
                    "flip_rate": float(np.mean(pred != base_pred)),
                    "n_flips": int(np.sum(pred != base_pred)),
                    "mean_conf_drop": float(np.mean(base_true_p - true_p)),
                    "clamped_soil_frac": scen_clamped[cname],
                    "median_abs_delta_gr": float(np.median(d_gr)),
                    "max_abs_delta_gr": float(np.max(d_gr)),
                },
            )
        results[vname] = v_res
    return results


# ---------------------------------------------------------------------------
# Step 3: Probes (b2 plant-removed + within-class soil Hue regression R^2)
# ---------------------------------------------------------------------------

def run_probes(
    feats: dict[str, np.ndarray],
    all_paths: list[Path],
    y_all: np.ndarray,
    n_repeats: int,
    n_perm: int,
    seed: int,
) -> dict:
    print(f"[INFO] Running b2 plant-removed probe & within-class soil Hue R^2 probe (repeats={n_repeats}, perms={n_perm})...")
    all_removed = [perturb_remove_plant(cv.imread(str(p))) for p in all_paths]
    soil_h_all = np.concatenate([feats["soil_h_train"], feats["soil_h_test"]])

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    perm_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rkf = RepeatedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)

    b2_res: dict[str, dict] = {}
    r2_res: dict[str, dict] = {}

    for vname, fn in EXTRACTORS.items():
        # (a) b2 plant-removed probe on 6 color/texture features
        X_rem_full = np.array([fn(im) for im in all_removed], dtype=np.float64)
        X_rem_6 = X_rem_full[:, BACKGROUND_FEATURE_IDX]
        clf = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=seed, n_jobs=1)
        bal = cross_val_score(clf, X_rem_6, y_all, cv=rskf, scoring="balanced_accuracy", n_jobs=-1)
        auc = cross_val_score(clf, X_rem_6, y_all, cv=rskf, scoring="roc_auc", n_jobs=-1)
        clf_p = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=seed, n_jobs=1)
        perm_auc, _, pval = permutation_test_score(
            clf_p,
            X_rem_6,
            y_all,
            cv=perm_cv,
            scoring="roc_auc",
            n_permutations=n_perm,
            random_state=seed,
            n_jobs=-1,
        )
        b2_res[vname] = {
            "balanced_acc_mean": float(bal.mean()),
            "balanced_acc_std": float(bal.std()),
            "roc_auc_mean": float(auc.mean()),
            "roc_auc_std": float(auc.std()),
            "perm_roc_auc": float(perm_auc),
            "perm_p_value": float(pval),
            "note": "Tautological by design (empty mask -> 0.0)" if vname == "V2" else "",
        }

        # (b) Within-class soil Hue regression R^2 probe (9 features -> soil_H_median)
        X_all = np.vstack([feats[f"{vname}_train"], feats[f"{vname}_test"]])
        r2_entry: dict[str, dict] = {}
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            mask_cls = y_all == cls_idx
            reg = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=seed, n_jobs=1)
            scores = cross_val_score(reg, X_all[mask_cls], soil_h_all[mask_cls], cv=rkf, scoring="r2", n_jobs=-1)
            r2_entry[cls_name] = {
                "n": int(np.sum(mask_cls)),
                "r2_mean": float(scores.mean()),
                "r2_std": float(scores.std()),
            }
        r2_res[vname] = r2_entry
        print(
            f"  [PROBE {vname}] b2: bal={bal.mean()*100:.2f}%, auc={auc.mean():.4f} (p={pval:.4f}) | "
            f"soil-Hue R2: crop={r2_entry['crop']['r2_mean']:+.3f}, weed={r2_entry['weed']['r2_mean']:+.3f}"
        )

    return {"b2_plant_removed": b2_res, "within_class_soil_hue_r2": r2_res}


# ---------------------------------------------------------------------------
# Step 4: Fold-Internal Photometric Augmentation (K=4, train folds only)
# ---------------------------------------------------------------------------

def generate_photometric_augs(img_bgr: np.ndarray, filename: str) -> list[np.ndarray]:
    """Deterministic K=4 photometric/scale augmentations (no geometric rotation/flip)."""
    base_seed = zlib.crc32(filename.encode("utf-8")) & 0xFFFFFFFF

    # 1) Global brightness V * U(0.8, 1.2)
    rng1 = np.random.default_rng(base_seed + 1)
    v_scale = float(rng1.uniform(0.80, 1.20))
    hsv = cv.cvtColor(img_bgr, cv.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_scale, 0.0, 255.0)
    aug1 = cv.cvtColor(hsv.astype(np.uint8), cv.COLOR_HSV2BGR)

    # 2) Global contrast alpha ~ U(0.8, 1.2) around mean
    rng2 = np.random.default_rng(base_seed + 2)
    alpha = float(rng2.uniform(0.80, 1.20))
    f_im = img_bgr.astype(np.float32)
    mean_bgr = f_im.mean(axis=(0, 1), keepdims=True)
    aug2 = np.clip((f_im - mean_bgr) * alpha + mean_bgr, 0.0, 255.0).astype(np.uint8)

    # 3) Mild zoom-in 10..15%
    rng3 = np.random.default_rng(base_seed + 3)
    crop_frac = float(rng3.uniform(0.10, 0.15))
    aug3 = perturb_zoom_in(img_bgr, crop_frac)

    # 4) Mild zoom-out 10% (reflect pad)
    aug4 = perturb_zoom_out(img_bgr, 0.10)
    return [aug1, aug2, aug3, aug4]


def load_or_extract_aug_features(
    all_paths: list[Path],
    cache_file: Path,
) -> dict[str, np.ndarray]:
    if cache_file.is_file():
        data = dict(np.load(cache_file))
        if len(data["V1_aug"]) == len(all_paths):
            print(f"[INFO] Loaded cached K=4 photometric augmentation features from {cache_file}")
            return data

    print("[INFO] Extracting K=4 photometric augmentation features (V1, V2) for 281 images (in-memory only)...")
    v1_aug = np.zeros((len(all_paths), 4, 9), dtype=np.float64)
    v2_aug = np.zeros((len(all_paths), 4, 9), dtype=np.float64)
    for i, p in enumerate(all_paths):
        im = cv.imread(str(p))
        augs = generate_photometric_augs(im, p.name)
        for k, aim in enumerate(augs):
            v1_aug[i, k] = EXTRACTORS["V1"](aim)
            v2_aug[i, k] = EXTRACTORS["V2"](aim)

    out = {"V1_aug": v1_aug, "V2_aug": v2_aug}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, **out)
    print(f"[INFO] Saved augmentation feature cache to {cache_file}")
    return out


def run_fold_internal_aug_cv(
    vname: str,
    X_all: np.ndarray,
    X_aug_all: np.ndarray,
    y_all: np.ndarray,
    splits: list,
    base_folds: dict[str, np.ndarray],
    seed: int,
) -> dict:
    """Train RF inside every CV fold adding K=4 augmented copies of ONLY tr_idx (zero val leakage)."""
    fold_acc, fold_bal, fold_f1, fold_cr, fold_wr, fold_unk, fold_cacc = [], [], [], [], [], [], []
    mean_n_val = float(np.mean([len(va) for _, va in splits]))
    mean_n_tr = float(np.mean([len(tr) for tr, _ in splits]))

    for tr_idx, va_idx in splits:
        # Strict leakage guard: val indices must never appear in training augmentation pool
        tr_set = set(tr_idx.tolist())
        va_set = set(va_idx.tolist())
        assert tr_set.isdisjoint(va_set), "Fold index overlap detected!"

        X_tr_aug = X_aug_all[tr_idx].reshape(-1, 9)
        y_tr_aug = np.repeat(y_all[tr_idx], X_aug_all.shape[1])
        X_tr_comb = np.vstack([X_all[tr_idx], X_tr_aug])
        y_tr_comb = np.concatenate([y_all[tr_idx], y_tr_aug])

        clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed, n_jobs=1)
        clf.fit(X_tr_comb, y_tr_comb)

        proba = clf.predict_proba(X_all[va_idx])
        y_va = y_all[va_idx]
        y_pred = np.argmax(proba, axis=1)
        max_c = np.max(proba, axis=1)
        unk = max_c < CONFIDENCE_THRESHOLD
        conf = ~unk

        fold_acc.append(float(accuracy_score(y_va, y_pred)))
        fold_bal.append(float(balanced_accuracy_score(y_va, y_pred)))
        fold_f1.append(float(f1_score(y_va, y_pred, average="macro", zero_division=0)))
        fold_cr.append(float(recall_score(y_va, y_pred, pos_label=0, zero_division=0)))
        fold_wr.append(float(recall_score(y_va, y_pred, pos_label=1, zero_division=0)))
        fold_unk.append(float(np.mean(unk)))
        fold_cacc.append(float(accuracy_score(y_va[conf], y_pred[conf])) if np.any(conf) else float("nan"))

    arr_f1 = np.array(fold_f1)
    arr_wr = np.array(fold_wr)
    nb_f1 = nadeau_bengio_paired_test(arr_f1, base_folds["macro_f1"], mean_n_val, mean_n_tr)
    nb_wr = nadeau_bengio_paired_test(arr_wr, base_folds["weed_recall"], mean_n_val, mean_n_tr)

    return {
        "variant": f"{vname}+aug",
        "cv_acc_mean": float(np.mean(fold_acc)),
        "cv_acc_std": float(np.std(fold_acc)),
        "cv_bal_acc_mean": float(np.mean(fold_bal)),
        "cv_macro_f1_mean": float(arr_f1.mean()),
        "cv_macro_f1_std": float(arr_f1.std()),
        "cv_crop_recall_mean": float(np.mean(fold_cr)),
        "cv_weed_recall_mean": float(arr_wr.mean()),
        "cv_unknown_rate_mean": float(np.mean(fold_unk)),
        "cv_confident_acc_mean": float(np.nanmean(fold_cacc)),
        "vs_unaugmented_f1": nb_f1,
        "vs_unaugmented_wr": nb_wr,
    }


def render_markdown(payload: dict) -> str:
    quick = payload["quick_mode"]
    mode_tag = " *(QUICK MODE)*" if quick else " *(FULL MODE — 10×5 CV, 200 perms)*"
    sc = payload["self_checks"]
    lines = [
        f"# FloraScan — Masked-Feature A/B Experiment (V0 vs V1 vs V2){mode_tag}",
        "",
        f"- **Dataset:** `dataset_clean` (`281` unique images: `224 train` / `57 test`; `203 crop`, `78 weed`)",
        f"- **V0 vs `cv_service` parity guard:** PASS (`max_abs_diff = {sc['parity_max_abs_diff']:.2e}`)",
        f"- **D4 invariance guard:** V0/V1/V2 color+GLCM exact (`max diff <= {max(v['max_color_glcm_diff'] for v in sc['d4_invariance'].values()):.2e}`), HOG rel diff `<= {max(v['max_hog_rel_diff'] for v in sc['d4_invariance'].values())*100:.2f}%`",
        f"- **Empty-mask fallback guard:** `{sc['empty_mask_fallback']}`",
        "",
        "## 1. Internal Performance — 10×5 Repeated Stratified CV (Train Only, n = 224) & 224/57 Holdout",
        "",
        "| Variant | Model | 10×5 CV Acc | 10×5 Macro-F1 | Δ F1 vs V0 (p_NB) | CV Crop Rec | CV Weed Rec | Unk @0.65 | Conf Acc | Holdout (57) Acc / F1 |",
        "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for vname in ("V0", "V1", "V2"):
        for mname in ("Random Forest", "Gradient Boosting", "Logistic Regression", "SVM (RBF)"):
            cv_m = payload["internal_cv"][vname][mname]
            ho_m = payload["internal_holdout"][vname][mname]
            unk_s = f"{cv_m['cv_unknown_rate_mean']*100:.1f}%" if cv_m["cv_unknown_rate_mean"] is not None else "N/A"
            cacc_s = f"{cv_m['cv_confident_acc_mean']*100:.2f}%" if cv_m["cv_confident_acc_mean"] is not None else "N/A"
            if vname == "V0":
                delta_s = "REF"
            else:
                nb = payload["paired_vs_v0"][vname][mname]["macro_f1"]
                delta_s = f"{nb['mean_delta']*100:+.2f} (`p={nb['p_nb']:.3f}`)"
            lines.append(
                f"| **{vname}** | {mname} | "
                f"{cv_m['cv_acc_mean']*100:.2f}% ± {cv_m['cv_acc_std']*100:.2f}% | "
                f"**{cv_m['cv_macro_f1_mean']*100:.2f}%** | {delta_s} | "
                f"{cv_m['cv_crop_recall_mean']*100:.2f}% | {cv_m['cv_weed_recall_mean']*100:.2f}% | "
                f"{unk_s} | {cacc_s} | "
                f"{ho_m['raw_acc']*100:.2f}% ({ho_m['n_correct']}/57) / {ho_m['macro_f1']*100:.2f}% |"
            )

    if payload.get("threshold_sweep_train_cv"):
        lines.extend([
            "",
            "### 1b. Confidence Threshold Risk–Coverage Sweep (V1 RF, Train-Only 10×5 Out-of-Fold, n = 224 / 2,240 preds)",
            "",
            "| Threshold | Unknown Rate | Confident Acc | Crop FP Rate (Sprayed) | Confident Weed Recall | Confident / Total |",
            "| :---: | ---: | ---: | ---: | ---: | :---: |",
        ])
        for row in payload["threshold_sweep_train_cv"]:
            mark = "**" if abs(row["threshold"] - CONFIDENCE_THRESHOLD) < 1e-9 else ""
            lines.append(
                f"| {mark}`{row['threshold']:.2f}`{mark} | {mark}{row['unknown_rate']*100:.1f}%{mark} | "
                f"{mark}{row['confident_acc']*100:.2f}%{mark} | {mark}{row['crop_fp_rate']*100:.2f}% ({row['crop_fp_count']}){mark} | "
                f"{mark}{row['confident_weed_recall']*100:.1f}%{mark} | {row['n_confident']}/{row['n_total_oof']} |"
            )

    lines.extend([
        "",
        "## 2. Soil-Hue Counterfactual Stress Test (RF on 57 Test Images, Green-Mask Protected)",
        "",
        "| Variant | Scenario | Raw Acc (k/57) | Δ vs Base | Flip Rate | Mean Conf Δ | Clamped Soil % | Med \\|Δgr\\| |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for vname in ("V0", "V1", "V2"):
        base_c = payload["soil_hue_stress"][vname]["baseline"]["n_correct"]
        for cname in ("baseline", "hue_+12", "hue_-12", "hue_class_swap"):
            r = payload["soil_hue_stress"][vname][cname]
            lines.append(
                f"| **{vname}** | `{cname}` | {r['raw_acc']*100:.2f}% ({r['n_correct']}/57) | "
                f"{r['n_correct']-base_c:+d} | **{r['flip_rate']*100:.1f}%** ({r['n_flips']}) | "
                f"{r['mean_conf_drop']:+.4f} | {r['clamped_soil_frac']*100:.2f}% | {r['median_abs_delta_gr']:.5f} |"
            )

    lines.extend([
        "",
        "## 3. Shortcut-Learning Probes (All 281 Images)",
        "",
        "### (a) Plant-Removed Probe (`b2`, 6 color/texture features)",
        "",
        "| Variant | Balanced Acc | ROC-AUC | Permuted AUC | Permutation p-value | Note |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    for vname in ("V0", "V1", "V2"):
        p = payload["probes"]["b2_plant_removed"][vname]
        lines.append(
            f"| **{vname}** | {p['balanced_acc_mean']*100:.2f}% ± {p['balanced_acc_std']*100:.2f}% | "
            f"**{p['roc_auc_mean']:.4f}** ± {p['roc_auc_std']:.4f} | {p['perm_roc_auc']:.4f} | "
            f"`{p['perm_p_value']:.4f}` | {p['note']} |"
        )

    lines.extend([
        "",
        "### (b) Within-Class Soil-Hue Regression Probe (9 features → `soil_H_median`, 10×5 CV R²)",
        "",
        "> Non-tautological leakage test: measures whether soil Hue can be predicted from the 9-element feature vector *within* each class independently (R² ≈ 0 means zero soil leakage).",
        "",
        "| Variant | Crop (`n=203`) Soil-Hue CV R² | Weed (`n=78`) Soil-Hue CV R² | Max Within-Class R² |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for vname in ("V0", "V1", "V2"):
        r2c = payload["probes"]["within_class_soil_hue_r2"][vname]["crop"]
        r2w = payload["probes"]["within_class_soil_hue_r2"][vname]["weed"]
        m_r2 = max(r2c["r2_mean"], r2w["r2_mean"])
        lines.append(
            f"| **{vname}** | `{r2c['r2_mean']:+.4f}` ± {r2c['r2_std']:.4f} | "
            f"`{r2w['r2_mean']:+.4f}` ± {r2w['r2_std']:.4f} | **`{m_r2:+.4f}`** |"
        )

    if payload.get("fold_augmentation"):
        lines.extend([
            "",
            "## 4. Fold-Internal Photometric Augmentation A/B (RF, K=4 in Train Folds Only)",
            "",
            "| Variant | CV Acc | CV Macro-F1 | Δ F1 vs Unaug (p_NB) | CV Weed Rec | Δ WR vs Unaug (p_NB) | Unk @0.65 | Conf Acc |",
            "| :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: |",
        ])
        for vname in ("V1", "V2"):
            a = payload["fold_augmentation"][vname]
            f1_nb = a["vs_unaugmented_f1"]
            wr_nb = a["vs_unaugmented_wr"]
            lines.append(
                f"| **{vname}+aug** | {a['cv_acc_mean']*100:.2f}% ± {a['cv_acc_std']*100:.2f}% | "
                f"**{a['cv_macro_f1_mean']*100:.2f}%** | {f1_nb['mean_delta']*100:+.2f} (`p={f1_nb['p_nb']:.3f}`) | "
                f"{a['cv_weed_recall_mean']*100:.2f}% | {wr_nb['mean_delta']*100:+.2f} (`p={wr_nb['p_nb']:.3f}`) | "
                f"{a['cv_unknown_rate_mean']*100:.1f}% | {a['cv_confident_acc_mean']*100:.2f}% |"
            )

    lines.extend([
        "",
        "## 5. Partial Phase 2 Gate Check (K1, K2, K3 — Internal Criteria; K4 in External Report)",
        "",
        "| Variant | K1 (Soil Swap Flip ≤5% & Within-Class R² ≤0.10 or <V0/2) | K2 (CV F1 ≥ V0−3.0 & ConfAcc ≥95%) | K3 (Holdout CropRec ≥90% & CV CropRec ≥ V0−3.0) | Internal Gate |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for vname in ("V1", "V2"):
        g = payload["internal_gate"][vname]
        lines.append(
            f"| **{vname}** | {'✅' if g['K1'] else '❌'} ({g['K1_detail']}) | "
            f"{'✅' if g['K2'] else '❌'} ({g['K2_detail']}) | "
            f"{'✅' if g['K3'] else '❌'} ({g['K3_detail']}) | "
            f"**{'PASS' if g['K1'] and g['K2'] and g['K3'] else 'FAIL'}** |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    workspace_root = repo_root.parent
    parser = argparse.ArgumentParser(description="Run V0 vs V1 vs V2 masked-feature A/B experiment.")
    parser.add_argument("--dataset", type=Path, default=repo_root / "archive" / "agri_data" / "dataset_clean")
    parser.add_argument("--cache-dir", type=Path, default=repo_root / "archive" / "feature_cache")
    parser.add_argument("--reports-dir", type=Path, default=repo_root / "reports")
    parser.add_argument("--quick", action="store_true", help="3x5 CV and 50 permutations for fast smoke test.")
    parser.add_argument("--no-augment", action="store_true", help="Skip Step 4 fold-internal augmentation.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_paths, y_train = load_split(args.dataset, "train")
    test_paths, y_test = load_split(args.dataset, "test")
    all_paths = train_paths + test_paths
    y_all = np.concatenate([y_train, y_test])

    # Step 0: Mandatory self-checks (parity, D4, empty mask)
    self_checks = run_self_checks(test_paths, workspace_root / "FloraScan")
    print(f"[PASS] Step 0 guards passed: parity={self_checks['parity_max_abs_diff']:.2e}, D4 & empty-mask OK")

    feats = load_or_extract_clean_features(train_paths, test_paths, args.cache_dir / "dataset_clean_v012.npz")

    # Step 1: 10x5 CV strictly on 224-train + 224/57 holdout across 4 models x 3 variants
    n_repeats = 3 if args.quick else 10
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=args.seed)
    splits = list(rskf.split(np.zeros(len(y_train)), y_train))
    mean_n_val = float(np.mean([len(va) for _, va in splits]))
    mean_n_tr = float(np.mean([len(tr) for tr, _ in splits]))

    internal_cv: dict[str, dict] = {}
    internal_folds: dict[str, dict] = {}
    internal_holdout: dict[str, dict] = {}
    model_names = ["Random Forest", "Gradient Boosting", "Logistic Regression", "SVM (RBF)"]

    print(f"[INFO] Running Step 1 ({n_repeats}x5 CV on 224-train + 224/57 holdout across 3 variants x 4 models)...")
    for vname in ("V0", "V1", "V2"):
        X_tr, X_te = feats[f"{vname}_train"], feats[f"{vname}_test"]
        cv_out = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_eval_model_cv)(mn, X_tr, y_train, splits, args.seed) for mn in model_names
        )
        internal_cv[vname] = {}
        internal_folds[vname] = {}
        internal_holdout[vname] = {}
        for mn, res in zip(model_names, cv_out):
            internal_cv[vname][mn] = res["summary"]
            internal_folds[vname][mn] = res["folds"]
            internal_holdout[vname][mn] = _eval_model_holdout(mn, X_tr, y_train, X_te, y_test, args.seed)
        rf_cv = internal_cv[vname]["Random Forest"]
        rf_ho = internal_holdout[vname]["Random Forest"]
        print(
            f"  [{vname} RF] 10x5 Train-CV (n=224): acc={rf_cv['cv_acc_mean']*100:.2f}% ± {rf_cv['cv_acc_std']*100:.2f}%, "
            f"F1={rf_cv['cv_macro_f1_mean']*100:.2f}%, WR={rf_cv['cv_weed_recall_mean']*100:.2f}% | "
            f"Holdout: {rf_ho['n_correct']}/57 ({rf_ho['raw_acc']*100:.2f}%)"
        )

    assert internal_holdout["V0"]["Random Forest"]["n_correct"] == 54, "V0 holdout sanity check failed (expected 54/57)"

    print("[INFO] Running Step 1b (224-train out-of-fold confidence threshold sweep for V1 RF)...")
    threshold_sweep_train_cv = _eval_threshold_sweep_train_cv(feats["V1_train"], y_train, splits, args.seed)

    paired_vs_v0: dict[str, dict] = {}
    for vname in ("V1", "V2"):
        paired_vs_v0[vname] = {}
        for mn in model_names:
            paired_vs_v0[vname][mn] = {
                "macro_f1": nadeau_bengio_paired_test(
                    internal_folds[vname][mn]["macro_f1"],
                    internal_folds["V0"][mn]["macro_f1"],
                    mean_n_val,
                    mean_n_tr,
                ),
                "weed_recall": nadeau_bengio_paired_test(
                    internal_folds[vname][mn]["weed_recall"],
                    internal_folds["V0"][mn]["weed_recall"],
                    mean_n_val,
                    mean_n_tr,
                ),
            }

    # Step 2: Soil-Hue counterfactual stress test
    print("[INFO] Running Step 2 (Soil-Hue counterfactual stress test: +12, -12, class-swap)...")
    soil_hue_stress = run_soil_hue_stress(
        feats,
        y_train,
        test_paths,
        y_test,
        args.reports_dir / "masked_features_examples",
        args.seed,
    )
    for vname in ("V0", "V1", "V2"):
        sw = soil_hue_stress[vname]["hue_class_swap"]
        print(
            f"  [{vname} hue_class_swap] acc={sw['raw_acc']*100:.2f}% ({sw['n_correct']}/57), "
            f"flip={sw['flip_rate']*100:.1f}% ({sw['n_flips']}), med|dGR|={sw['median_abs_delta_gr']:.5f}"
        )

    # Step 3: Probes
    n_perm = 50 if args.quick else 200
    probes = run_probes(feats, all_paths, y_all, n_repeats=n_repeats, n_perm=n_perm, seed=args.seed)

    # Step 4: Fold-internal photometric augmentation (V1, V2)
    fold_aug = {}
    if not args.no_augment:
        aug_feats = load_or_extract_aug_features(all_paths, args.cache_dir / "dataset_clean_aug_v12.npz")
        print("[INFO] Running Step 4 (Fold-internal K=4 photometric augmentation CV on 224-train for V1 & V2)...")
        for vname in ("V1", "V2"):
            X_tr = feats[f"{vname}_train"]
            fold_aug[vname] = run_fold_internal_aug_cv(
                vname,
                X_tr,
                aug_feats[f"{vname}_aug"][: len(y_train)],
                y_train,
                splits,
                internal_folds[vname]["Random Forest"],
                args.seed,
            )
            a = fold_aug[vname]
            print(
                f"  [{vname}+aug RF] CV F1={a['cv_macro_f1_mean']*100:.2f}% "
                f"(dF1={a['vs_unaugmented_f1']['mean_delta']*100:+.2f}, p={a['vs_unaugmented_f1']['p_nb']:.3f}) | "
                f"WR={a['cv_weed_recall_mean']*100:.2f}% (dWR={a['vs_unaugmented_wr']['mean_delta']*100:+.2f}, p={a['vs_unaugmented_wr']['p_nb']:.3f})"
            )

    # Evaluate K1, K2, K3 (internal Phase 2 criteria)
    v0_rf_cv = internal_cv["V0"]["Random Forest"]
    v0_r2_c = probes["within_class_soil_hue_r2"]["V0"]["crop"]["r2_mean"]
    v0_r2_w = probes["within_class_soil_hue_r2"]["V0"]["weed"]["r2_mean"]
    internal_gate: dict[str, dict] = {}
    for vname in ("V1", "V2"):
        swap_flip = soil_hue_stress[vname]["hue_class_swap"]["flip_rate"]
        r2_c = probes["within_class_soil_hue_r2"][vname]["crop"]["r2_mean"]
        r2_w = probes["within_class_soil_hue_r2"][vname]["weed"]["r2_mean"]
        k1_r2_c = (r2_c <= 0.10) or (v0_r2_c > 0 and r2_c < 0.5 * v0_r2_c)
        k1_r2_w = (r2_w <= 0.10) or (v0_r2_w > 0 and r2_w < 0.5 * v0_r2_w)
        k1 = (swap_flip <= 0.05) and k1_r2_c and k1_r2_w

        rf_cv = internal_cv[vname]["Random Forest"]
        rf_ho = internal_holdout[vname]["Random Forest"]
        k2 = (
            (rf_cv["cv_macro_f1_mean"] >= v0_rf_cv["cv_macro_f1_mean"] - 0.03)
            and (rf_cv["cv_confident_acc_mean"] >= 0.95)
        )
        k3 = (
            (rf_ho["crop_recall"] >= 0.90)
            and (rf_cv["cv_crop_recall_mean"] >= v0_rf_cv["cv_crop_recall_mean"] - 0.03)
        )
        internal_gate[vname] = {
            "K1": bool(k1),
            "K1_detail": f"swap_flip={swap_flip*100:.1f}%, R2_c={r2_c:+.2f}, R2_w={r2_w:+.2f}",
            "K2": bool(k2),
            "K2_detail": f"dF1={(rf_cv['cv_macro_f1_mean']-v0_rf_cv['cv_macro_f1_mean'])*100:+.2f}, ConfAcc={rf_cv['cv_confident_acc_mean']*100:.1f}%",
            "K3": bool(k3),
            "K3_detail": f"HO_CR={rf_ho['crop_recall']*100:.1f}%, dCV_CR={(rf_cv['cv_crop_recall_mean']-v0_rf_cv['cv_crop_recall_mean'])*100:+.2f}",
        }

    payload = {
        "quick_mode": args.quick,
        "cv_scope": "train_only_224",
        "seed": args.seed,
        "n_repeats": n_repeats,
        "n_perm": n_perm,
        "self_checks": self_checks,
        "internal_cv": internal_cv,
        "threshold_sweep_train_cv": threshold_sweep_train_cv,
        "internal_holdout": internal_holdout,
        "paired_vs_v0": paired_vs_v0,
        "soil_hue_stress": soil_hue_stress,
        "probes": probes,
        "fold_augmentation": fold_aug,
        "internal_gate": internal_gate,
    }

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.reports_dir / "masked_features_ab.json"
    md_path = args.reports_dir / "masked_features_ab.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(f"[INFO] Wrote {md_path} and {json_path}")


if __name__ == "__main__":
    main()
