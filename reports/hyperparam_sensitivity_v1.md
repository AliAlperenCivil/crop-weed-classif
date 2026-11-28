# FloraScan — Random Forest Hyperparameter Sensitivity Analysis *(FULL MODE — 10×5 CV)*

- **Data:** `dataset_clean/train` ONLY (`n = 224`; `dataset_clean/test` was **never loaded**)
- **CV protocol:** `10×5` Repeated Stratified K-Fold (`50` shared splits, `seed=42`)
- **Production reference:** `depth=10, msl=1, cw=None`
- **Extractor parity guard (`cv_service`):** PASS (`max_abs_diff = 0.00e+00`)

## 1. Top 10 Configurations by Macro-F1 (+ Production Reference)

| Rank | Config (`depth / msl / cw`) | CV Acc | Macro-F1 | Δ F1 vs Ref (p_NB) | Weed Recall | Δ WR (p_NB) | Train Acc | Gap | Unk @0.65 | Conf Acc | Mean Depth |
| :---: | :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `depth=6, msl=3, cw=balanced` | 94.28% | **92.91%** | +0.18 (`p=0.932`) | 91.17% | +4.92 (`p=0.252`) | 99.51% | 5.23 | 14.1% | 98.43% | 5.3 |
| 2 | `depth=6, msl=1, cw=None` | 94.47% | **92.89%** | +0.16 (`p=0.812`) | 86.87% | +0.63 (`p=0.651`) | 100.00% | 5.53 | 10.4% | 97.74% | 5.8 |
| 3 | `depth=7, msl=3, cw=balanced` | 94.24% | **92.85%** | +0.12 (`p=0.955`) | 91.00% | +4.76 (`p=0.269`) | 99.50% | 5.26 | 14.0% | 98.38% | 5.4 |
| 4 | `depth=8, msl=3, cw=balanced` | 94.24% | **92.85%** | +0.12 (`p=0.955`) | 91.00% | +4.76 (`p=0.269`) | 99.50% | 5.26 | 14.0% | 98.38% | 5.5 |
| 5 | `depth=10, msl=3, cw=balanced` | 94.24% | **92.85%** | +0.12 (`p=0.955`) | 91.00% | +4.76 (`p=0.269`) | 99.50% | 5.26 | 14.0% | 98.38% | 5.5 |
| 6 | `depth=None, msl=3, cw=balanced` | 94.24% | **92.85%** | +0.12 (`p=0.955`) | 91.00% | +4.76 (`p=0.269`) | 99.50% | 5.26 | 14.0% | 98.38% | 5.5 |
| 7 | `depth=7, msl=2, cw=None` | 94.42% | **92.84%** | +0.11 (`p=0.915`) | 87.38% | +1.14 (`p=0.618`) | 99.72% | 5.30 | 11.0% | 97.87% | 5.8 |
| 8 | `depth=8, msl=2, cw=None` | 94.38% | **92.79%** | +0.06 (`p=0.954`) | 87.38% | +1.14 (`p=0.618`) | 99.73% | 5.35 | 11.0% | 97.87% | 5.8 |
| 9 | `depth=10, msl=2, cw=None` | 94.38% | **92.79%** | +0.06 (`p=0.954`) | 87.38% | +1.14 (`p=0.618`) | 99.73% | 5.35 | 11.0% | 97.87% | 5.8 |
| 10 | `depth=None, msl=2, cw=None` | 94.38% | **92.79%** | +0.06 (`p=0.954`) | 87.38% | +1.14 (`p=0.618`) | 99.73% | 5.35 | 11.0% | 97.87% | 5.8 |
| REF | `depth=10, msl=1, cw=None` | 94.38% | **92.73%** | +0.00 (`p=1.000`) | 86.24% | +0.00 (`p=1.000`) | 100.00% | 5.62 | 10.2% | 97.85% | 6.3 |

## 2. Marginal Effect of `max_depth` (`min_samples_leaf=1, class_weight=None`)

| `max_depth` | Mean Realized Depth | Mean Leaves | Train Acc | CV Acc | Gap | Macro-F1 | Weed Recall | Unk @0.65 | Conf Acc |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3` | 3.00 | 6.6 | 98.55% | 93.48% | 5.07 | 91.65% | 85.28% | 14.6% | 97.95% |
| `4` | 4.00 | 9.6 | 99.68% | 94.11% | 5.57 | 92.39% | 85.77% | 11.7% | 97.87% |
| `5` | 4.97 | 12.0 | 100.00% | 94.29% | 5.71 | 92.61% | 86.24% | 10.8% | 97.85% |
| `6` | 5.75 | 13.4 | 100.00% | 94.47% | 5.53 | 92.89% | 86.87% | 10.4% | 97.74% |
| `7` | 6.17 | 13.9 | 100.00% | 94.38% | 5.62 | 92.73% | 86.24% | 10.6% | 97.93% |
| `8` | 6.29 | 14.0 | 100.00% | 94.38% | 5.62 | 92.73% | 86.24% | 10.2% | 97.85% |
| `10` **(REF)** | 6.33 | 14.0 | 100.00% | 94.38% | 5.62 | 92.73% | 86.24% | 10.2% | 97.85% |
| `None` | 6.33 | 14.0 | 100.00% | 94.38% | 5.62 | 92.73% | 86.24% | 10.2% | 97.85% |

## 3. Effect of `class_weight` (`None` vs `balanced`, at `min_samples_leaf=1`)

| `max_depth` | Unweighted Macro-F1 / Weed Rec / Unk | Balanced Macro-F1 / Weed Rec / Unk | Δ Weed Recall (p_NB vs REF) |
| :---: | :---: | :---: | :---: |
| `3` | 91.65% / 85.28% / 14.6% | 89.95% / 92.29% / 14.6% | +6.05 pts (`p=0.137`) |
| `4` | 92.39% / 85.77% / 11.7% | 91.69% / 88.26% / 14.8% | +2.01 pts (`p=0.588`) |
| `5` | 92.61% / 86.24% / 10.8% | 91.52% / 84.69% / 12.5% | -1.55 pts (`p=0.674`) |
| `6` | 92.89% / 86.87% / 10.4% | 91.31% / 83.14% / 11.4% | -3.10 pts (`p=0.480`) |
| `7` | 92.73% / 86.24% / 10.6% | 91.24% / 82.65% / 11.3% | -3.59 pts (`p=0.395`) |
| `8` | 92.73% / 86.24% / 10.2% | 91.29% / 82.67% / 11.2% | -3.58 pts (`p=0.386`) |
| `10` | 92.73% / 86.24% / 10.2% | 91.42% / 82.99% / 11.1% | -3.26 pts (`p=0.428`) |
| `None` | 92.73% / 86.24% / 10.2% | 91.42% / 82.99% / 11.1% | -3.26 pts (`p=0.428`) |

## 4. 1-SE Simplicity Rule & Phase 2(b) Decision Gate (Pre-Registered Criteria)

- **Best Macro-F1 config:** `depth=6, msl=3, cw=balanced` — Macro-F1 = `92.91%` (SE_naive = `0.54%`)
- **1-SE simplest candidate:** `depth=4, msl=3, cw=balanced` — Macro-F1 = `92.47%`, Weed Recall = `91.96%`, Gap = `5.19` pts
- **Configs passing ALL 4 Phase 2(b) gate criteria:** `0`

**Gate 2(b) Automatic Verdict:** `NO_SIGNIFICANT_IMPROVEMENT` — no configuration satisfies all 4 pre-registered criteria over the production reference (`max_depth=10, msl=1, cw=None`).
