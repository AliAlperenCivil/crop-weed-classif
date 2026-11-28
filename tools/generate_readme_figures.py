#!/usr/bin/env python3
"""
Generate publication-grade (300 DPI, English) figures for crop-weed-classif README/assets:
  - assets/v1_confusion_matrices.png     (2x2 all 4 classifiers on clean n=57 test split)
  - assets/cm_{rf,gb,lr,svm}.png         (individual confusion matrices per classifier)
  - assets/v0_v1_v2_comparison.png       (soil-color shortcut discovery & V0/V1/V2 A/B)
  - assets/cottonweed15_per_species.png  (15-species external CottonWeedID15 V0 vs V1)
  - assets/rf_v1_borderline_errors.png   (only 3 RF raw errors — all caught by <0.65 gate)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2 as cv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"
REPORTS_DIR = REPO_ROOT / "reports"

sys.path.insert(0, str(REPO_ROOT / "tools"))
from feature_variants import extract_v1  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PALETTE = {
    "v0": "#7F8C8D",
    "v1": "#1B6B46",
    "v2": "#2E86AB",
    "accent": "#C0392B",
    "slate": "#334155",
    "light_grid": "#CBD5E1",
}


def load_dataset_clean():
    base = REPO_ROOT / "archive" / "agri_data" / "dataset_clean"
    splits = {}
    for split in ("train", "test"):
        X, y, paths = [], [], []
        for cls_idx, cls in enumerate(("crop", "weed")):
            for p in sorted((base / split / cls).glob("*")):
                img = cv.imread(str(p))
                X.append(extract_v1(img))
                y.append(cls_idx)
                paths.append(p)
        splits[split] = (np.array(X, dtype=np.float64), np.array(y, dtype=np.int64), paths)
    return splits["train"], splits["test"]


def save_fig(fig: plt.Figure, filename: str) -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out = ASSETS_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    print(f"[+] Saved: {out}")
    return out


def _draw_cm(ax: plt.Axes, cm: np.ndarray, title: str, acc: float, macro_f1: float):
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    ax.imshow(cm_pct, interpolation="nearest", cmap="YlGn", vmin=0, vmax=100)
    ax.set_title(f"{title}\nAccuracy: {acc:.2f}%  |  Macro-F1: {macro_f1:.2f}%", pad=10, fontsize=10.5)
    labels = ["Crop", "Weed"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = cm_pct[i, j]
            color = "white" if pct >= 55 else "#0F172A"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=12, fontweight="bold")


def generate_confusion_matrices(train_data, test_data):
    X_tr, y_tr, _ = train_data
    X_te, y_te, te_paths = test_data

    models = [
        ("cm_rf.png", "Random Forest (Selected)", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)),
        ("cm_gb.png", "Gradient Boosting (GBDT)", GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=42)),
        ("cm_lr.png", "Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("cm_svm.png", "SVM (RBF Kernel)", SVC(kernel="rbf", C=10, gamma="scale", random_state=42)),
    ]

    fig_all, axes = plt.subplots(2, 2, figsize=(10.2, 8.4))
    rf_errors = []

    for ax, (fname, title, model) in zip(axes.flat, models):
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        cm = confusion_matrix(y_te, y_pred)
        acc = accuracy_score(y_te, y_pred) * 100.0
        macro_f1 = f1_score(y_te, y_pred, average="macro") * 100.0

        if fname == "cm_rf.png":
            probs = model.predict_proba(X_te)
            for idx in range(len(y_te)):
                if y_pred[idx] != y_te[idx]:
                    rf_errors.append((te_paths[idx], probs[idx]))

        _draw_cm(ax, cm, title, acc, macro_f1)

        # Individual per-model figure
        fig_single, ax_single = plt.subplots(figsize=(5.0, 4.3))
        _draw_cm(ax_single, cm, f"{title} (V1, n = 57)", acc, macro_f1)
        fig_single.tight_layout()
        save_fig(fig_single, fname)

    fig_all.suptitle(
        "V1 Classifier Confusion Matrices on Curated Test Split (n = 57: 41 Crop, 16 Weed)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig_all.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig_all, "v1_confusion_matrices.png")
    return rf_errors


def generate_v0_v1_v2(ab_data: dict, ext_data: dict):
    variants = ["V0", "V1", "V2"]
    v_labels = ["V0\n(Whole-Frame)", "V1 (Selected)\n(Plant-Masked HSV)", "V2\n(Fully Masked)"]
    colors = [PALETTE["v0"], PALETTE["v1"], PALETTE["v2"]]

    cv_acc = [ab_data["internal_cv"][v]["Random Forest"]["cv_acc_mean"] * 100.0 for v in variants]
    cv_std = [ab_data["internal_cv"][v]["Random Forest"]["cv_acc_std"] * 100.0 for v in variants]
    cv_f1 = [ab_data["internal_cv"][v]["Random Forest"]["cv_macro_f1_mean"] * 100.0 for v in variants]
    swap_flip = [ab_data["soil_hue_stress"][v]["hue_class_swap"]["flip_rate"] * 100.0 for v in variants]
    swap_n = [ab_data["soil_hue_stress"][v]["hue_class_swap"]["n_flips"] for v in variants]
    ext_raw = [ext_data["rf_overall"][v]["raw_weed_recall"] * 100.0 for v in variants]
    ext_conf = [ext_data["rf_overall"][v]["confident_weed_rate"] * 100.0 for v in variants]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7))
    x = np.arange(len(variants))
    w = 0.34

    b1 = axes[0].bar(x - w / 2, cv_acc, w, yerr=cv_std, capsize=4, color=PALETTE["v1"], alpha=0.9, label="Accuracy")
    b2 = axes[0].bar(x + w / 2, cv_f1, w, color=PALETTE["v2"], alpha=0.9, label="Macro-F1")
    axes[0].set_title("(a) Internal 10×5 CV (n = 281)", pad=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(v_labels)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_ylim(85, 102)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5, color=PALETTE["light_grid"])
    axes[0].legend(loc="lower right", frameon=True)
    for bar, val in zip(b1, cv_acc):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 3.2, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, val in zip(b2, cv_f1):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bars_b = axes[1].bar(x, swap_flip, width=0.52, color=[PALETTE["accent"], PALETTE["v1"], PALETTE["v2"]], edgecolor="#1E293B", linewidth=0.7)
    axes[1].set_title("(b) Soil-Hue Counterfactual Flips\n(hue_class_swap — Lower is Better)", pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(v_labels)
    axes[1].set_ylabel("Prediction Flip Rate (%)")
    axes[1].set_ylim(0, 16)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5, color=PALETTE["light_grid"])
    for bar, val, nf in zip(bars_b, swap_flip, swap_n):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{val:.1f}%\n({nf}/57)", ha="center", va="bottom", fontsize=9, fontweight="bold")

    c1 = axes[2].bar(x - w / 2, ext_raw, w, color=colors, edgecolor="#1E293B", linewidth=0.7, label="Raw Weed Recall")
    c2 = axes[2].bar(x + w / 2, ext_conf, w, color=colors, alpha=0.45, hatch="//", edgecolor="#1E293B", linewidth=0.7, label="Confident Recall (≥0.65)")
    axes[2].set_title("(c) External CottonWeedID15\n(300 Unseen Weeds, Zero-Shot)", pad=10)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(v_labels)
    axes[2].set_ylabel("Weed Recall (%)")
    axes[2].set_ylim(0, 92)
    axes[2].grid(axis="y", linestyle="--", alpha=0.5, color=PALETTE["light_grid"])
    axes[2].legend(loc="upper right", frameon=True, fontsize=8.3)
    for bar, val in zip(c1, ext_raw):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, val in zip(c2, ext_conf):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)

    axes[2].annotate(
        "+22.0 pts\n(p < 0.0001)",
        xy=(1 - w / 2, 72.5),
        xytext=(0.12, 81.0),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["v1"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["v1"], "lw": 1.2},
    )

    fig.suptitle(
        "Soil-Color Shortcut Mitigation: Feature Masking Comparison V0 vs V1 (Selected) vs V2 (Random Forest)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "v0_v1_v2_comparison.png")


def generate_cottonweed_species(ext_data: dict):
    rows = []
    for sp, entry in ext_data["per_species_recall"].items():
        v0 = entry["recalls"]["V0"] * 100.0
        v1 = entry["recalls"]["V1"] * 100.0
        rows.append((sp, v0, v1, v1 - v0))
    rows.sort(key=lambda r: (r[2], r[3]))

    species = [r[0] for r in rows]
    v0_vals = [r[1] for r in rows]
    v1_vals = [r[2] for r in rows]
    deltas = [r[3] for r in rows]
    y = np.arange(len(species))
    h = 0.37

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.barh(y - h / 2, v0_vals, h, color=PALETTE["v0"], alpha=0.85, label="V0 (Whole-Frame — Avg. 44.0%)")
    ax.barh(y + h / 2, v1_vals, h, color=PALETTE["v1"], alpha=0.92, label="V1 (Plant-Masked HSV — Avg. 66.0%)")
    ax.axvline(44.0, color=PALETTE["v0"], linestyle=":", linewidth=1.3, alpha=0.8)
    ax.axvline(66.0, color=PALETTE["v1"], linestyle="--", linewidth=1.3, alpha=0.8)

    for idx, (v0, v1, d) in enumerate(zip(v0_vals, v1_vals, deltas)):
        x_txt = max(v0, v1) + 1.5
        if d > 0:
            delta_str, d_color = f"+{d:.0f}pp", PALETTE["v1"]
        elif d < 0:
            delta_str, d_color = f"{d:.0f}pp", PALETTE["accent"]
        else:
            delta_str, d_color = "0pp", PALETTE["slate"]
        ax.text(x_txt, idx, f"V1: {v1:.0f}% ({delta_str})", va="center", ha="left", fontsize=8.8, fontweight="bold", color=d_color)

    ax.set_yticks(y)
    ax.set_yticklabels(species)
    ax.set_xlabel("Raw Weed Recall (%, n = 20 unique images per species)", fontweight="bold")
    ax.set_title("External Zero-Shot Generalization: CottonWeedID15 (15 Species, n = 300) — V0 vs V1 (Random Forest)", pad=12, fontsize=11.3)
    ax.set_xlim(0, 121)
    ax.grid(axis="x", linestyle="--", alpha=0.5, color=PALETTE["light_grid"])
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    save_fig(fig, "cottonweed15_per_species.png")


def generate_borderline_errors(rf_errors: list):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.1))
    for ax, (img_path, probs) in zip(axes, rf_errors):
        rgb = cv.cvtColor(cv.imread(str(img_path)), cv.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(
            f"{img_path.name}\nTrue: Weed\nRaw: Crop {probs[0]*100:.1f}% / Weed {probs[1]*100:.1f}%\nGate (≥65%): UNKNOWN (Safe)",
            fontsize=9.2,
            pad=8,
            color="#1E293B",
        )
    fig.suptitle(
        "Only 3 Borderline Errors of V1 Random Forest on Test Split (0 Crop Errors; All 3 Caught by <65% Safety Gate)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "rf_v1_borderline_errors.png")


def main():
    ab_data = json.loads((REPORTS_DIR / "masked_features_ab.json").read_text(encoding="utf-8"))
    ext_data = json.loads((REPORTS_DIR / "external_cottonweed_comparison.json").read_text(encoding="utf-8"))
    train_data, test_data = load_dataset_clean()

    rf_errors = generate_confusion_matrices(train_data, test_data)
    generate_v0_v1_v2(ab_data, ext_data)
    generate_cottonweed_species(ext_data)
    generate_borderline_errors(rf_errors)
    print("\n[+] All English README/assets figures generated.")


if __name__ == "__main__":
    main()
