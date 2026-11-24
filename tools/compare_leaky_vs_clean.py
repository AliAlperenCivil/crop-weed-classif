#!/usr/bin/env python3
"""
Compare all 4 classifiers (Random Forest, SVM, Logistic Regression, Gradient Boosting)
across 4 scenarios to isolate data leakage/label cleanup vs 4-direction GLCM effects:
  S0: dataset_final (leaky + noisy) + 1-direction GLCM  [Legacy baseline]
  S1: dataset_final (leaky + noisy) + 4-direction GLCM  [GLCM effect only]
  S2: dataset_clean (dedup + clean) + 1-direction GLCM  [Cleanup effect only]
  S3: dataset_clean (dedup + clean) + 4-direction GLCM  [New production candidate]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.svm import SVC


CLASS_NAMES = ["crop", "weed"]
CONFIDENCE_THRESHOLD = 0.65


def extract_features(image_path: str, four_dir_glcm: bool) -> list[float] | None:
    img = cv.imread(image_path)
    if img is None:
        return None

    img = cv.resize(img, (128, 128))
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    h_mean = float(np.mean(hsv[:, :, 0]))
    s_mean = float(np.mean(hsv[:, :, 1]))
    v_mean = float(np.mean(hsv[:, :, 2]))

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv.inRange(hsv, lower_green, upper_green)
    green_ratio = float(np.count_nonzero(mask) / (128 * 128))

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contour_count = float(len(contours))
    area = float(sum(cv.contourArea(c) for c in contours))

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4] if four_dir_glcm else [0]
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=angles,
        levels=256,
        symmetric=True,
        normed=True,
    )
    if four_dir_glcm:
        contrast = float(np.mean(graycoprops(glcm, "contrast")))
        homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    else:
        contrast = float(graycoprops(glcm, "contrast")[0, 0])
        homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])

    hog_feat = hog(
        gray,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    hog_mean = float(np.mean(hog_feat))

    return [
        h_mean, s_mean, v_mean,
        green_ratio,
        contour_count, area,
        contrast, homogeneity,
        hog_mean,
    ]


def load_dataset_features(
    dataset_dir: Path,
    four_dir_glcm: bool,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tag = f"{dataset_dir.name}_{'glcm4' if four_dir_glcm else 'glcm1'}.npz"
    cache_file = cache_dir / tag if cache_dir else None
    if cache_file and cache_file.is_file():
        data = np.load(cache_file)
        return data["X_train"], data["y_train"], data["X_test"], data["y_test"]

    X_train, y_train, X_test, y_test = [], [], [], []
    for label, cls in enumerate(CLASS_NAMES):
        train_folder = dataset_dir / "train" / cls
        test_folder = dataset_dir / "test" / cls
        for fn in sorted(os.listdir(train_folder)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                feat = extract_features(str(train_folder / fn), four_dir_glcm)
                if feat is not None:
                    X_train.append(feat)
                    y_train.append(label)
        for fn in sorted(os.listdir(test_folder)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                feat = extract_features(str(test_folder / fn), four_dir_glcm)
                if feat is not None:
                    X_test.append(feat)
                    y_test.append(label)

    arrs = (
        np.array(X_train, dtype=np.float64),
        np.array(y_train, dtype=np.int64),
        np.array(X_test, dtype=np.float64),
        np.array(y_test, dtype=np.int64),
    )
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, X_train=arrs[0], y_train=arrs[1], X_test=arrs[2], y_test=arrs[3])
    return arrs


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def make_models() -> dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=3, random_state=42
        ),
    }


def evaluate_scenario(
    name: str,
    dataset_dir: Path,
    four_dir_glcm: bool,
    is_clean: bool,
    cache_dir: Path | None,
) -> dict:
    X_train, y_train, X_test, y_test = load_dataset_features(dataset_dir, four_dir_glcm, cache_dir)
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    results = {
        "scenario": name,
        "dataset": dataset_dir.name,
        "glcm": "4-dir" if four_dir_glcm else "1-dir",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": {},
    }

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

    for model_name, model in make_models().items():
        # 5-fold CV on train (matches classification.py)
        cv5 = cross_val_score(model, X_train, y_train, cv=5)

        # Fit and evaluate on held-out test
        model.fit(X_train, y_train)
        train_acc = float(model.score(X_train, y_train))
        y_pred = model.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        n_correct = int(np.sum(y_pred == y_test))
        ci_lo, ci_hi = wilson_ci(n_correct, len(y_test))

        entry = {
            "train_acc": train_acc,
            "test_acc": test_acc,
            "test_correct": n_correct,
            "test_total": int(len(y_test)),
            "wilson_95_ci": [ci_lo, ci_hi],
            "macro_f1": macro_f1,
            "cv5_mean": float(cv5.mean()),
            "cv5_std": float(cv5.std()),
            "cv5_folds": [float(v) for v in cv5],
        }

        if model_name == "Random Forest":
            rf_oob = RandomForestClassifier(
                n_estimators=200, max_depth=10, random_state=42, oob_score=True
            )
            rf_oob.fit(X_train, y_train)
            entry["oob_acc"] = float(rf_oob.oob_score_)

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)
            max_conf = probs.max(axis=1)
            unk_mask = max_conf < CONFIDENCE_THRESHOLD
            entry["unknown_rate_at_065"] = float(np.mean(unk_mask))
            if np.any(~unk_mask):
                entry["confident_acc_at_065"] = float(
                    accuracy_score(y_test[~unk_mask], y_pred[~unk_mask])
                )
            else:
                entry["confident_acc_at_065"] = None

        if is_clean:
            rep_scores = cross_val_score(make_models()[model_name], X_all, y_all, cv=rskf)
            entry["repeated_cv_10x5_mean"] = float(rep_scores.mean())
            entry["repeated_cv_10x5_std"] = float(rep_scores.std())

        results["models"][model_name] = entry

    return results


def render_markdown(scenarios: list[dict]) -> str:
    lines = [
        "# FloraScan — Leaky (`dataset_final`) vs Clean (`dataset_clean`) Model Comparison",
        "",
        "Four scenarios isolate the effect of deduplication + label cleaning vs. 4-direction GLCM averaging:",
        "- **S0:** `dataset_final` + 1-dir GLCM *(legacy leaky baseline — 93.8% clone leakage & 34 label errors, including 8 in test)*",
        "- **S1:** `dataset_final` + 4-dir GLCM *(GLCM effect only on leaky split)*",
        "- **S2:** `dataset_clean` + 1-dir GLCM *(deduplication + label cleanup only)*",
        "- **S3:** `dataset_clean` + 4-dir GLCM *(production candidate)*",
        "",
        "> **Methodological note:** S0 and S1 test accuracies are evaluated against `dataset_final/test`, which contains 8 verified mislabeled images and 93.8% near-duplicate leakage from `train`. S2 and S3 are evaluated on zero-leakage, label-cleaned unique photographs.",
        "",
        "## Summary Table (All 4 Models)",
        "",
        "| Scenario | Dataset (Train/Test) | GLCM | Model | Test Acc | Wilson 95% CI | Macro-F1 | Train 5-Fold CV | Full 10×5 CV | Unknown @0.65 |",
        "| :--- | :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for sc in scenarios:
        ds_str = f"`{sc['dataset']}` ({sc['n_train']}/{sc['n_test']})"
        for mname, m in sc["models"].items():
            ci = m["wilson_95_ci"]
            ci_str = f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]"
            cv5_str = f"{m['cv5_mean']*100:.2f}% ± {m['cv5_std']*100:.2f}%"
            rcv_str = (
                f"{m['repeated_cv_10x5_mean']*100:.2f}% ± {m['repeated_cv_10x5_std']*100:.2f}%"
                if "repeated_cv_10x5_mean" in m
                else "—"
            )
            unk_str = (
                f"{m['unknown_rate_at_065']*100:.1f}%"
                if "unknown_rate_at_065" in m
                else "N/A"
            )
            lines.append(
                f"| **{sc['scenario']}** | {ds_str} | {sc['glcm']} | {mname} | "
                f"**{m['test_acc']*100:.2f}%** ({m['test_correct']}/{m['test_total']}) | "
                f"{ci_str} | {m['macro_f1']*100:.2f}% | {cv5_str} | {rcv_str} | {unk_str} |"
            )

    lines.extend(["", "## Random Forest Overfitting & Calibration Check", ""])
    lines.append("| Scenario | Train Acc | OOB Acc | 5-Fold CV | Test Acc | Full 10×5 CV | Unknown @0.65 | Acc on Confident |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sc in scenarios:
        rf = sc["models"]["Random Forest"]
        rcv = (
            f"{rf['repeated_cv_10x5_mean']*100:.2f}% ± {rf['repeated_cv_10x5_std']*100:.2f}%"
            if "repeated_cv_10x5_mean" in rf
            else "—"
        )
        conf_acc = f"{rf['confident_acc_at_065']*100:.2f}%" if rf.get("confident_acc_at_065") is not None else "—"
        lines.append(
            f"| **{sc['scenario']}** (`{sc['dataset']}`, {sc['glcm']}) | "
            f"{rf['train_acc']*100:.2f}% | {rf['oob_acc']*100:.2f}% | {rf['cv5_mean']*100:.2f}% | "
            f"**{rf['test_acc']*100:.2f}%** | {rcv} | {rf['unknown_rate_at_065']*100:.1f}% | {conf_acc} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run leaky vs clean 4-scenario benchmark comparison.")
    parser.add_argument("--dataset-final", type=Path, default=repo_root / "archive" / "agri_data" / "dataset_final")
    parser.add_argument("--dataset-clean", type=Path, default=repo_root / "archive" / "agri_data" / "dataset_clean")
    parser.add_argument("--reports-dir", type=Path, default=repo_root / "reports")
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    configs = [
        ("S0", args.dataset_final, False, False),
        ("S1", args.dataset_final, True, False),
        ("S2", args.dataset_clean, False, True),
        ("S3", args.dataset_clean, True, True),
    ]
    scenarios = []
    for name, ds_dir, four_dir, is_clean in configs:
        print(f"[INFO] Running {name}: {ds_dir.name} ({'4-dir' if four_dir else '1-dir'} GLCM)...")
        scenarios.append(evaluate_scenario(name, ds_dir, four_dir, is_clean, args.cache_dir))

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.reports_dir / "leaky_vs_clean_comparison.json"
    md_path = args.reports_dir / "leaky_vs_clean_comparison.md"
    json_path.write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
    md_text = render_markdown(scenarios)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"[INFO] Wrote {md_path} and {json_path}")


if __name__ == "__main__":
    main()
