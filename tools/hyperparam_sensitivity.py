#!/usr/bin/env python3
"""
Phase 1-2 (Read-Only): Random Forest Hyperparameter Sensitivity Analysis on dataset_clean/train ONLY.

Evaluates 64 configurations (max_depth x min_samples_leaf x class_weight) using 10x5 Repeated
Stratified CV on dataset_clean/train (224 images) without ever accessing dataset_clean/test.
Computes Nadeau-Bengio corrected paired t-tests against the production reference
(max_depth=10, min_samples_leaf=1, class_weight=None) and applies the 1-SE simplicity rule.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold

from robustness_common import (
    CONFIDENCE_THRESHOLD,
    extract_features_from_array,
    load_split,
    verify_cv_service_parity,
)
from feature_variants import EXTRACTORS


MAX_DEPTHS = [3, 4, 5, 6, 7, 8, 10, None]
MIN_SAMPLES_LEAFS = [1, 2, 3, 5]
CLASS_WEIGHTS = [None, "balanced"]


def nadeau_bengio_paired_test(
    scores_cfg: np.ndarray,
    scores_ref: np.ndarray,
    n_val: float,
    n_tr: float,
) -> dict:
    """
    Nadeau-Bengio (2003) corrected paired t-test for repeated k-fold CV.
    Also reports naive SE and fold win rate.
    """
    diffs = np.asarray(scores_cfg, dtype=np.float64) - np.asarray(scores_ref, dtype=np.float64)
    m = len(diffs)
    mean_d = float(np.mean(diffs))
    var_d = float(np.var(diffs, ddof=1)) if m > 1 else 0.0
    se_naive = math.sqrt(var_d / m) if m > 0 else 0.0
    win_rate = float(np.mean(diffs > 0))

    if var_d <= 1e-18:
        t_nb = 0.0
        p_nb = 1.0
        se_nb = 0.0
    else:
        var_nb = (1.0 / m + n_val / n_tr) * var_d
        se_nb = math.sqrt(var_nb)
        t_nb = mean_d / se_nb
        p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=m - 1))

    return {
        "mean_delta": mean_d,
        "se_naive": se_naive,
        "se_nb": se_nb,
        "t_nb": float(t_nb),
        "p_nb": p_nb,
        "win_rate": win_rate,
    }


def evaluate_config(
    X_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    max_depth: int | None,
    min_samples_leaf: int,
    class_weight: str | None,
    seed: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run all repeated-CV folds with a single fit+predict_proba per fold."""
    fold_acc, fold_bal, fold_f1, fold_wr = [], [], [], []
    fold_unk, fold_conf_acc, fold_train_acc = [], [], []

    for tr_idx, va_idx in splits:
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_train[tr_idx], y_train[tr_idx])
        fold_train_acc.append(float(clf.score(X_train[tr_idx], y_train[tr_idx])))

        proba = clf.predict_proba(X_train[va_idx])
        y_va = y_train[va_idx]
        y_pred = np.argmax(proba, axis=1)
        max_conf = np.max(proba, axis=1)
        unk_mask = max_conf < CONFIDENCE_THRESHOLD
        conf_mask = ~unk_mask

        fold_acc.append(float(accuracy_score(y_va, y_pred)))
        fold_bal.append(float(balanced_accuracy_score(y_va, y_pred)))
        fold_f1.append(float(f1_score(y_va, y_pred, average="macro", zero_division=0)))
        fold_wr.append(float(recall_score(y_va, y_pred, pos_label=1, zero_division=0)))
        fold_unk.append(float(np.mean(unk_mask)))
        if np.any(conf_mask):
            fold_conf_acc.append(float(accuracy_score(y_va[conf_mask], y_pred[conf_mask])))
        else:
            fold_conf_acc.append(float("nan"))

    # Single fit on full train to measure realized tree complexity
    full_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=1,
    )
    full_clf.fit(X_train, y_train)
    mean_depth = float(np.mean([est.get_depth() for est in full_clf.estimators_]))
    mean_leaves = float(np.mean([est.get_n_leaves() for est in full_clf.estimators_]))

    arrs = {
        "acc": np.array(fold_acc, dtype=np.float64),
        "bal_acc": np.array(fold_bal, dtype=np.float64),
        "macro_f1": np.array(fold_f1, dtype=np.float64),
        "weed_recall": np.array(fold_wr, dtype=np.float64),
        "unknown_rate": np.array(fold_unk, dtype=np.float64),
        "confident_acc": np.array(fold_conf_acc, dtype=np.float64),
        "train_acc": np.array(fold_train_acc, dtype=np.float64),
    }

    summary = {
        "max_depth": "None" if max_depth is None else int(max_depth),
        "min_samples_leaf": int(min_samples_leaf),
        "class_weight": "None" if class_weight is None else class_weight,
        "cv_acc_mean": float(arrs["acc"].mean()),
        "cv_acc_std": float(arrs["acc"].std()),
        "cv_bal_acc_mean": float(arrs["bal_acc"].mean()),
        "cv_macro_f1_mean": float(arrs["macro_f1"].mean()),
        "cv_macro_f1_std": float(arrs["macro_f1"].std()),
        "cv_weed_recall_mean": float(arrs["weed_recall"].mean()),
        "cv_weed_recall_std": float(arrs["weed_recall"].std()),
        "cv_unknown_rate_mean": float(arrs["unknown_rate"].mean()),
        "cv_confident_acc_mean": float(np.nanmean(arrs["confident_acc"])),
        "train_acc_mean": float(arrs["train_acc"].mean()),
        "gap": float(arrs["train_acc"].mean() - arrs["acc"].mean()),
        "mean_tree_depth": mean_depth,
        "mean_n_leaves": mean_leaves,
    }
    return summary, arrs


def complexity_key(row: dict) -> tuple[int, int, int]:
    """Simpler first: smaller max_depth, larger min_samples_leaf, unweighted preferred."""
    md = 999 if row["max_depth"] == "None" else int(row["max_depth"])
    msl = int(row["min_samples_leaf"])
    cw = 0 if row["class_weight"] == "None" else 1
    return (md, -msl, cw)


def cfg_label(row: dict) -> str:
    return f"depth={row['max_depth']}, msl={row['min_samples_leaf']}, cw={row['class_weight']}"


def render_markdown(
    rows: list[dict],
    ref_row: dict,
    best_row: dict,
    one_se_row: dict,
    recommended_rows: list[dict],
    n_train: int,
    n_repeats: int,
    parity_diff: float,
    quick: bool,
) -> str:
    mode_tag = f" *(QUICK MODE — {n_repeats}×5 CV)*" if quick else f" *(FULL MODE — {n_repeats}×5 CV)*"
    by_f1 = sorted(rows, key=lambda r: (-r["cv_macro_f1_mean"], complexity_key(r)))
    lines = [
        f"# FloraScan — Random Forest Hyperparameter Sensitivity Analysis{mode_tag}",
        "",
        f"- **Data:** `dataset_clean/train` ONLY (`n = {n_train}`; `dataset_clean/test` was **never loaded**)",
        f"- **CV protocol:** `{n_repeats}×5` Repeated Stratified K-Fold (`{n_repeats*5}` shared splits, `seed=42`)",
        f"- **Production reference:** `{cfg_label(ref_row)}`",
        f"- **Extractor parity guard (`cv_service`):** PASS (`max_abs_diff = {parity_diff:.2e}`)",
        "",
        "## 1. Top 10 Configurations by Macro-F1 (+ Production Reference)",
        "",
        "| Rank | Config (`depth / msl / cw`) | CV Acc | Macro-F1 | Δ F1 vs Ref (p_NB) | Weed Recall | Δ WR (p_NB) | Train Acc | Gap | Unk @0.65 | Conf Acc | Mean Depth |",
        "| :---: | :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    shown = list(by_f1[:10])
    if ref_row not in shown:
        shown.append(ref_row)

    for rank_idx, r in enumerate(shown, start=1):
        is_ref = r is ref_row
        rank_str = "REF" if is_ref and rank_idx > 10 else (f"{rank_idx} (REF)" if is_ref else str(rank_idx))
        lines.append(
            f"| {rank_str} | `{cfg_label(r)}` | "
            f"{r['cv_acc_mean']*100:.2f}% | **{r['cv_macro_f1_mean']*100:.2f}%** | "
            f"{r['f1_delta']*100:+.2f} (`p={r['f1_p_nb']:.3f}`) | "
            f"{r['cv_weed_recall_mean']*100:.2f}% | {r['wr_delta']*100:+.2f} (`p={r['wr_p_nb']:.3f}`) | "
            f"{r['train_acc_mean']*100:.2f}% | {r['gap']*100:.2f} | "
            f"{r['cv_unknown_rate_mean']*100:.1f}% | {r['cv_confident_acc_mean']*100:.2f}% | "
            f"{r['mean_tree_depth']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Marginal Effect of `max_depth` (`min_samples_leaf=1, class_weight=None`)",
        "",
        "| `max_depth` | Mean Realized Depth | Mean Leaves | Train Acc | CV Acc | Gap | Macro-F1 | Weed Recall | Unk @0.65 | Conf Acc |",
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    md_rows = [r for r in rows if r["min_samples_leaf"] == 1 and r["class_weight"] == "None"]
    md_rows.sort(key=lambda r: 999 if r["max_depth"] == "None" else int(r["max_depth"]))
    for r in md_rows:
        tag = " **(REF)**" if r is ref_row else ""
        lines.append(
            f"| `{r['max_depth']}`{tag} | {r['mean_tree_depth']:.2f} | {r['mean_n_leaves']:.1f} | "
            f"{r['train_acc_mean']*100:.2f}% | {r['cv_acc_mean']*100:.2f}% | {r['gap']*100:.2f} | "
            f"{r['cv_macro_f1_mean']*100:.2f}% | {r['cv_weed_recall_mean']*100:.2f}% | "
            f"{r['cv_unknown_rate_mean']*100:.1f}% | {r['cv_confident_acc_mean']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Effect of `class_weight` (`None` vs `balanced`, at `min_samples_leaf=1`)",
        "",
        "| `max_depth` | Unweighted Macro-F1 / Weed Rec / Unk | Balanced Macro-F1 / Weed Rec / Unk | Δ Weed Recall (p_NB vs REF) |",
        "| :---: | :---: | :---: | :---: |",
    ])
    for md in MAX_DEPTHS:
        md_key = "None" if md is None else int(md)
        r_none = next(r for r in rows if r["max_depth"] == md_key and r["min_samples_leaf"] == 1 and r["class_weight"] == "None")
        r_bal = next(r for r in rows if r["max_depth"] == md_key and r["min_samples_leaf"] == 1 and r["class_weight"] == "balanced")
        lines.append(
            f"| `{md_key}` | "
            f"{r_none['cv_macro_f1_mean']*100:.2f}% / {r_none['cv_weed_recall_mean']*100:.2f}% / {r_none['cv_unknown_rate_mean']*100:.1f}% | "
            f"{r_bal['cv_macro_f1_mean']*100:.2f}% / {r_bal['cv_weed_recall_mean']*100:.2f}% / {r_bal['cv_unknown_rate_mean']*100:.1f}% | "
            f"{r_bal['wr_delta']*100:+.2f} pts (`p={r_bal['wr_p_nb']:.3f}`) |"
        )

    lines.extend([
        "",
        "## 4. 1-SE Simplicity Rule & Phase 2(b) Decision Gate (Pre-Registered Criteria)",
        "",
        f"- **Best Macro-F1 config:** `{cfg_label(best_row)}` — Macro-F1 = `{best_row['cv_macro_f1_mean']*100:.2f}%` (SE_naive = `{best_row['cv_macro_f1_std']/math.sqrt(n_repeats*5)*100:.2f}%`)",
        f"- **1-SE simplest candidate:** `{cfg_label(one_se_row)}` — Macro-F1 = `{one_se_row['cv_macro_f1_mean']*100:.2f}%`, Weed Recall = `{one_se_row['cv_weed_recall_mean']*100:.2f}%`, Gap = `{one_se_row['gap']*100:.2f}` pts",
        f"- **Configs passing ALL 4 Phase 2(b) gate criteria:** `{len(recommended_rows)}`",
    ])
    if recommended_rows:
        for r in recommended_rows:
            lines.append(
                f"  - Candidate: `{cfg_label(r)}` (Δ F1={r['f1_delta']*100:+.2f}, p={r['f1_p_nb']:.3f}; "
                f"Δ WR={r['wr_delta']*100:+.2f}, p={r['wr_p_nb']:.3f}; Conf Acc={r['cv_confident_acc_mean']*100:.2f}%; Unk={r['cv_unknown_rate_mean']*100:.1f}%)"
            )
        lines.append("\n**Gate 2(b) Automatic Verdict:** `CANDIDATE_FOUND_AWAITING_APPROVAL` *(no model modified)*.")
    else:
        lines.append(
            "\n**Gate 2(b) Automatic Verdict:** `NO_SIGNIFICANT_IMPROVEMENT` — no configuration satisfies all 4 pre-registered criteria over the production reference (`max_depth=10, msl=1, cw=None`)."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    workspace_root = repo_root.parent
    parser = argparse.ArgumentParser(description="Run Phase 1-2 RF hyperparameter sensitivity analysis (train-only).")
    parser.add_argument("--dataset", type=Path, default=repo_root / "archive" / "agri_data" / "dataset_clean")
    parser.add_argument("--reports-dir", type=Path, default=repo_root / "reports")
    parser.add_argument("--cache", type=Path, default=None, help="Optional .npz feature cache (only X_train/y_train read).")
    parser.add_argument("--variant", choices=["v0", "v1", "v2"], default="v0", help="Feature variant to evaluate (default: v0).")
    parser.add_argument("--quick", action="store_true", help="Use 3x5 CV for fast smoke testing.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    vkey = args.variant.upper()
    extractor = EXTRACTORS[vkey]

    # Strictly load ONLY train split; never touch test/
    train_paths, y_train = load_split(args.dataset, "train")
    for p in train_paths:
        assert "test" not in p.parts, f"Test file leaked into hyperparameter search: {p}"

    parity_diff = verify_cv_service_parity(train_paths[:10], workspace_root / "FloraScan")
    print(f"[PASS] Parity guard vs cv_service verified on 10 train images (max_abs_diff={parity_diff:.2e})")

    if args.cache and args.cache.is_file():
        data = np.load(args.cache)
        x_key = f"{vkey}_train" if f"{vkey}_train" in data else "X_train"
        X_train = np.array(data[x_key], dtype=np.float64)
        assert len(X_train) == len(train_paths), "Cache length mismatch!"
        if "y_train" in data:
            assert np.array_equal(np.array(data["y_train"], dtype=np.int64), y_train), "Cache label mismatch!"
        # Verify first 10 rows match live extraction bit-for-bit
        for i in range(min(10, len(train_paths))):
            live = np.array(extractor(cv.imread(str(train_paths[i]))), dtype=np.float64)
            if not np.allclose(X_train[i], live, rtol=0.0, atol=1e-12):
                print(f"[ERROR] Cache mismatch on row {i} ({train_paths[i].name})", file=sys.stderr)
                sys.exit(3)
        print(f"[INFO] Loaded and verified {vkey} X_train ({X_train.shape}) from cache {args.cache}")
    else:
        X_train = np.array(
            [extractor(cv.imread(str(p))) for p in train_paths],
            dtype=np.float64,
        )
        print(f"[INFO] Extracted {vkey} X_train ({X_train.shape}) live from {args.dataset / 'train'}")

    n_repeats = 3 if args.quick else 10
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=args.seed)
    splits = list(rskf.split(X_train, y_train))
    n_folds = len(splits)
    mean_n_val = float(np.mean([len(va) for _, va in splits]))
    mean_n_tr = float(np.mean([len(tr) for tr, _ in splits]))
    print(f"[INFO] Running 64 configurations across {n_folds} shared splits ({n_repeats}x5 CV)...")

    combos = list(itertools.product(MAX_DEPTHS, MIN_SAMPLES_LEAFS, CLASS_WEIGHTS))
    results = Parallel(n_jobs=-1, prefer="processes")(
        delayed(evaluate_config)(X_train, y_train, splits, md, msl, cw, args.seed)
        for md, msl, cw in combos
    )
    rows: list[dict] = []
    fold_store: list[dict[str, np.ndarray]] = []
    ref_idx = -1

    for idx, ((md, msl, cw), (summary, arrs)) in enumerate(zip(combos, results)):
        rows.append(summary)
        fold_store.append(arrs)
        if md == 10 and msl == 1 and cw is None:
            ref_idx = idx
    print(f"  Completed all {len(combos)} configs.", flush=True)

    assert ref_idx >= 0
    ref_row = rows[ref_idx]
    ref_f1 = fold_store[ref_idx]["macro_f1"]
    ref_wr = fold_store[ref_idx]["weed_recall"]

    # Compute paired Nadeau-Bengio stats vs reference
    for r, arrs in zip(rows, fold_store):
        st_f1 = nadeau_bengio_paired_test(arrs["macro_f1"], ref_f1, mean_n_val, mean_n_tr)
        st_wr = nadeau_bengio_paired_test(arrs["weed_recall"], ref_wr, mean_n_val, mean_n_tr)
        r.update({
            "f1_delta": st_f1["mean_delta"],
            "f1_se_naive": st_f1["se_naive"],
            "f1_se_nb": st_f1["se_nb"],
            "f1_p_nb": st_f1["p_nb"],
            "f1_win_rate": st_f1["win_rate"],
            "wr_delta": st_wr["mean_delta"],
            "wr_se_naive": st_wr["se_naive"],
            "wr_se_nb": st_wr["se_nb"],
            "wr_p_nb": st_wr["p_nb"],
            "wr_win_rate": st_wr["win_rate"],
        })

    # 1-SE simplicity rule (based on best Macro-F1 and its naive SE across folds)
    best_row = max(rows, key=lambda r: (r["cv_macro_f1_mean"], -complexity_key(r)[0]))
    se_best = best_row["cv_macro_f1_std"] / math.sqrt(n_folds)
    within_1se = [r for r in rows if r["cv_macro_f1_mean"] >= best_row["cv_macro_f1_mean"] - se_best]
    one_se_row = min(within_1se, key=complexity_key)

    # Evaluate Phase 2(b) 4 pre-registered criteria
    ref_se_f1 = ref_row["cv_macro_f1_std"] / math.sqrt(n_folds)
    one_se_ck = complexity_key(one_se_row)
    recommended: list[dict] = []
    for r in rows:
        if r is ref_row:
            continue
        cond1_f1 = (r["f1_delta"] > 0.0) and (r["f1_p_nb"] < 0.05)
        cond1_wr = (
            (r["cv_macro_f1_mean"] >= ref_row["cv_macro_f1_mean"] - ref_se_f1)
            and (r["wr_delta"] >= 0.03)
            and (r["wr_p_nb"] < 0.05)
        )
        cond2 = r["cv_confident_acc_mean"] >= (ref_row["cv_confident_acc_mean"] - 0.01)
        cond3 = r["cv_unknown_rate_mean"] <= (ref_row["cv_unknown_rate_mean"] + 0.05)
        cond4 = complexity_key(r) <= one_se_ck
        r["passes_gate_2b"] = bool((cond1_f1 or cond1_wr) and cond2 and cond3 and cond4)
        if r["passes_gate_2b"]:
            recommended.append(r)

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.variant == "v0" else f"_{args.variant}"
    csv_path = args.reports_dir / f"hyperparam_sensitivity{suffix}.csv"
    md_path = args.reports_dir / f"hyperparam_sensitivity{suffix}.md"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_text = render_markdown(
        rows,
        ref_row,
        best_row,
        one_se_row,
        recommended,
        n_train=len(X_train),
        n_repeats=n_repeats,
        parity_diff=parity_diff,
        quick=args.quick,
    )
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[INFO] Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
