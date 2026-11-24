# FloraScan — Random Forest Hyperparameter Sensitivity Analysis *(FULL MODE — 10×5 CV)*

- **Data:** `dataset_clean/train` ONLY (`n = 224`; `dataset_clean/test` was **never loaded**)
- **CV protocol:** `10×5` Repeated Stratified K-Fold (`50` shared splits, `seed=42`)
- **Production reference:** `depth=10, msl=1, cw=None`
- **Extractor parity guard (`cv_service`):** PASS (`max_abs_diff = 0.00e+00`)

## 1. Top 10 Configurations by Macro-F1 (+ Production Reference)

| Rank | Config (`depth / msl / cw`) | CV Acc | Macro-F1 | Δ F1 vs Ref (p_NB) | Weed Recall | Δ WR (p_NB) | Train Acc | Gap | Unk @0.65 | Conf Acc | Mean Depth |
| :---: | :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `depth=7, msl=1, cw=None` | 94.50% | **92.95%** | +0.18 (`p=0.633`) | 87.90% | +0.33 (`p=0.699`) | 100.00% | 5.50 | 10.2% | 97.87% | 6.2 |
| 2 | `depth=8, msl=1, cw=None` | 94.41% | **92.83%** | +0.06 (`p=0.787`) | 87.73% | +0.17 (`p=0.787`) | 100.00% | 5.59 | 10.3% | 97.92% | 6.3 |
| 3 (REF) | `depth=10, msl=1, cw=None` | 94.37% | **92.77%** | +0.00 (`p=1.000`) | 87.56% | +0.00 (`p=1.000`) | 100.00% | 5.63 | 10.3% | 97.92% | 6.4 |
| 4 | `depth=None, msl=1, cw=None` | 94.37% | **92.77%** | +0.00 (`p=1.000`) | 87.56% | +0.00 (`p=1.000`) | 100.00% | 5.63 | 10.3% | 97.92% | 6.4 |
| 5 | `depth=6, msl=1, cw=None` | 94.23% | **92.62%** | -0.15 (`p=0.737`) | 87.56% | +0.00 (`p=1.000`) | 100.00% | 5.77 | 10.2% | 97.97% | 5.8 |
| 6 | `depth=5, msl=1, cw=None` | 94.23% | **92.61%** | -0.16 (`p=0.861`) | 87.71% | +0.14 (`p=0.939`) | 99.94% | 5.71 | 10.4% | 97.91% | 4.9 |
| 7 | `depth=7, msl=2, cw=None` | 94.10% | **92.42%** | -0.35 (`p=0.782`) | 87.33% | -0.23 (`p=0.938`) | 99.43% | 5.33 | 10.5% | 97.85% | 5.6 |
| 8 | `depth=8, msl=2, cw=None` | 94.06% | **92.36%** | -0.41 (`p=0.743`) | 87.18% | -0.38 (`p=0.895`) | 99.43% | 5.37 | 10.5% | 97.85% | 5.7 |
| 9 | `depth=10, msl=2, cw=None` | 94.06% | **92.36%** | -0.41 (`p=0.743`) | 87.18% | -0.38 (`p=0.895`) | 99.43% | 5.37 | 10.5% | 97.85% | 5.7 |
| 10 | `depth=None, msl=2, cw=None` | 94.06% | **92.36%** | -0.41 (`p=0.743`) | 87.18% | -0.38 (`p=0.895`) | 99.43% | 5.37 | 10.5% | 97.85% | 5.7 |

## 2. Marginal Effect of `max_depth` (`min_samples_leaf=1, class_weight=None`)

| `max_depth` | Mean Realized Depth | Mean Leaves | Train Acc | CV Acc | Gap | Macro-F1 | Weed Recall | Unk @0.65 | Conf Acc |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3` | 3.00 | 6.9 | 98.93% | 93.43% | 5.50 | 91.61% | 86.12% | 12.4% | 98.12% |
| `4` | 3.99 | 10.2 | 99.36% | 93.70% | 5.66 | 91.93% | 86.58% | 11.1% | 97.95% |
| `5` | 4.95 | 12.4 | 99.94% | 94.23% | 5.71 | 92.61% | 87.71% | 10.4% | 97.91% |
| `6` | 5.77 | 13.8 | 100.00% | 94.23% | 5.77 | 92.62% | 87.56% | 10.2% | 97.97% |
| `7` | 6.18 | 14.3 | 100.00% | 94.50% | 5.50 | 92.95% | 87.90% | 10.2% | 97.87% |
| `8` | 6.32 | 14.4 | 100.00% | 94.41% | 5.59 | 92.83% | 87.73% | 10.3% | 97.92% |
| `10` **(REF)** | 6.39 | 14.5 | 100.00% | 94.37% | 5.63 | 92.77% | 87.56% | 10.3% | 97.92% |
| `None` | 6.41 | 14.5 | 100.00% | 94.37% | 5.63 | 92.77% | 87.56% | 10.3% | 97.92% |

## 3. Effect of `class_weight` (`None` vs `balanced`, at `min_samples_leaf=1`)

| `max_depth` | Unweighted Macro-F1 / Weed Rec / Unk | Balanced Macro-F1 / Weed Rec / Unk | Δ Weed Recall (p_NB vs REF) |
| :---: | :---: | :---: | :---: |
| `3` | 91.61% / 86.12% / 12.4% | 90.38% / 90.12% / 11.8% | +2.55 pts (`p=0.414`) |
| `4` | 91.93% / 86.58% / 11.1% | 91.27% / 88.36% / 9.9% | +0.79 pts (`p=0.771`) |
| `5` | 92.61% / 87.71% / 10.4% | 91.90% / 87.40% / 9.9% | -0.17 pts (`p=0.950`) |
| `6` | 92.62% / 87.56% / 10.2% | 91.99% / 86.41% / 9.6% | -1.15 pts (`p=0.712`) |
| `7` | 92.95% / 87.90% / 10.2% | 92.05% / 85.76% / 10.1% | -1.81 pts (`p=0.570`) |
| `8` | 92.83% / 87.73% / 10.3% | 92.18% / 86.09% / 10.2% | -1.47 pts (`p=0.635`) |
| `10` | 92.77% / 87.56% / 10.3% | 92.19% / 86.09% / 10.0% | -1.47 pts (`p=0.635`) |
| `None` | 92.77% / 87.56% / 10.3% | 92.19% / 86.09% / 10.0% | -1.47 pts (`p=0.635`) |

## 4. 1-SE Simplicity Rule & Phase 2(b) Decision Gate (Pre-Registered Criteria)

- **Best Macro-F1 config:** `depth=7, msl=1, cw=None` — Macro-F1 = `92.95%` (SE_naive = `0.58%`)
- **1-SE simplest candidate:** `depth=5, msl=1, cw=None` — Macro-F1 = `92.61%`, Weed Recall = `87.71%`, Gap = `5.71` pts
- **Configs passing ALL 4 Phase 2(b) gate criteria:** `0`

**Gate 2(b) Automatic Verdict:** `NO_SIGNIFICANT_IMPROVEMENT` — no configuration satisfies all 4 pre-registered criteria over the production reference (`max_depth=10, msl=1, cw=None`).
