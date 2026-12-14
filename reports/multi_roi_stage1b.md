# Stage 1b Report — Non-DL Region Proposer Ablation, Label Audit & Nested 5-Fold Evaluation

> **Strict Isolation Guarantee:** Evaluated solely on `dataset_clean/train` (`n = 224` images, `391` GT boxes). The `57`-image holdout test split was **never touched**. `main`, `FloraScan`, `flora_model.joblib`, and `DECISIONS.md` remain untouched. Pre-registered K1–K4 thresholds were NOT altered.

- **V1 Parity Guard:** PASS (`max_abs_diff = 0.00e+00`)
- **Grid Size:** `24` variants (`≤ 24` cap; `open=['default', 'small3']`, `merge=['default_close', 'dilate_1pct']`, `min_area=[0.003, 0.001]`, `indices=['hsv', 'exg_otsu', 'exgr_zero']`)
- **Final Pre-Registered Verdict:** **`NO-GO (OUTER-FOLD K1 < 75%)`**

---

## 1. Step 1 — Ablation of Current `robot_edge.py` Pipeline (`A0 → A3`)

| Stage | Proposals (avg/img) | GT Recall `IoU≥0.30` | Multi-Box Rec | K2a Split | K2b Unmatched (`<0.30`) | GT Boxes with `0` Mask Pixels | Median GT Mask Fill |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `A0_raw_hsv` | `15279` (`68.21`) | **84.91%** (`332/391`) | 75.1% | 18.29 | 97.8% | `0` | 39.2% |
| `A1_plus_open` | `3396` (`15.16`) | **80.31%** (`314/391`) | 69.5% | 4.98 | 90.8% | `0` | 37.1% |
| `A2_plus_close` | `1869` (`8.34`) | **85.42%** (`334/391`) | 74.6% | 2.42 | 82.4% | `0` | 38.8% |
| `A3_plus_min_area_0.3pct` | `526` (`2.35`) | **67.52%** (`264/391`) | 41.8% | 1.34 | 50.8% | `0` | 38.8% |

### Root-Cause Proof for the `127` GT Boxes Missed at `A3`
- **Not a color-mask blind spot:** `0/127` have zero raw HSV pixels; `99/127` (`78.0%`) have `≥ 20%` raw green fill (median `30.4%`).
- **`MORPH_OPEN` was NOT the primary culprit:** wiped `0/127` boxes to zero pixels and caused only `10` recall losses (`A0 → A1`).
- **`MORPH_CLOSE` helped overall:** lifted recall from `80.31%` to **`85.42%`** while losing only `3` boxes.
- **True dominant bottleneck = `min_area = 0.3%`:** **`70/127` (`55.1%`)** were **already caught at `A2`** and discarded solely by `min_area = 0.3%` (median missed GT bbox area = `0.77%`, whose contour fill is `~30%` → `< 0.3%`).
- Remaining `45/127` never reached `IoU ≥ 0.30` even at `A0` (touching/merged leaves or sparse thin weeds).

---

## 2. Step 2 — Visual Label-Completeness Audit (`seed=42`, `40` FP Proposals + `40` Missed GT Boxes)

> Contact sheets saved under `reports/stage1b_audit/` (`fp_proposals_page1..2.png`, `missed_gt_page1..2.png`). Verdicts below were visually audited by the assistant and are **pending user spot-check confirmation**.

- **Audited `40` Unmatched (`IoU < 0.30`) Proposals (K2b validity):**
  - **Unlabeled real plant / edge neighbor plant:** **`26/40` (`65.0%`)** — exceeds the pre-registered `≥ 30%` label-incompleteness trigger.
  - **Detached leaf fragment of an already-labeled GT plant:** `13/40` (`32.5%`).
  - **Uncertain / faint debris:** `1/40` (`2.5%`); **Pure soil/background noise:** **`0/40` (`0.0%`)**.
- **Audited `40` Missed GT Boxes:** `34/40` (`85.0%`) clear separate small seedlings, `4/40` (`10.0%`) leaf-touching/merged plants, `2/40` (`5.0%`) thin/faint weeds, **`0/40` invalid labels**.

---

## 3. Step 3 & 4 — Nested 5-Fold Group-Stratified Evaluation (`24` Variants, `224` Train Only)

### 3a. Unbiased Outer-Fold Results (Variant Selected Strictly on 4 Inner Folds, Evaluated on 5th Fold)

| Outer Fold | Out Imgs / GT | Selected Variant (Inner 4 Folds) | Inner Feasible (K2)? | Outer K1 (`≥75%`) | Outer Multi-Box Rec | Outer K2a (`≤2.0`) | Outer K2b (`≤50%`) | Outer Noise (`<0.10`) |
| :---: | :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | `45` / `100` | `hsv|open=small3|minA=0.3%|merge=default_close` | Yes | **58.00%** | 34.4% | 1.23 | 48.6% | 43.2% |
| Fold 2 | `45` / `78` | `hsv|open=small3|minA=0.3%|merge=default_close` | Yes | **67.95%** | 40.5% | 1.29 | 49.5% | 47.7% |
| Fold 3 | `45` / `76` | `hsv|open=small3|minA=0.3%|merge=default_close` | Yes | **69.74%** | 43.9% | 1.20 | 48.0% | 42.0% |
| Fold 4 | `45` / `69` | `hsv|open=small3|minA=0.3%|merge=default_close` | Yes | **79.71%** | 60.6% | 1.43 | 53.0% | 50.4% |
| Fold 5 | `44` / `68` | `hsv|open=small3|minA=0.3%|merge=default_close` | Yes | **79.41%** | 60.6% | 1.28 | 48.5% | 45.6% |
| **Outer Mean** | `224` / `391` | Mode: `hsv|open=small3|minA=0.3%|merge=default_close` (`5/5`) | `5/5` | **70.96%** ± 8.08% | **48.0%** | **1.29** | **49.6%** | 45.8% |

- **Audit-Adjusted K2b Estimate (Thesis Limitation Note Only):** 17.3% (if `65.0%` unlabeled-plant share excluded; **informational only**)

### 3b. All `24` Pre-Registered Variants on Full `224`-Train (Sorted by K1 Recall; Descriptive Reference)

| # | Variant | PC ms/img | Props/img | K1 (`IoU≥0.30`) | `IoU≥0.50` | Single-Box | Multi-Box | K2a Split | K2b (`<0.30`) | Noise (`<0.10`) | Passes K1+K2? |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `exg_otsu|open=small3|minA=0.1%|merge=dilate_1pct` | `4.92` | `5.29` | **89.26%** | 75.7% | 98.3% | 81.7% | 1.93 | 70.6% | 63.3% | No |
| 2 | `hsv|open=small3|minA=0.1%|merge=dilate_1pct` | `0.54` | `5.52` | **88.75%** | 77.5% | 98.3% | 80.8% | 1.84 | 72.2% | 65.9% | No |
| 3 | `exgr_zero|open=small3|minA=0.1%|merge=dilate_1pct` | `3.29` | `5.19` | **86.96%** | 72.6% | 97.2% | 78.4% | 1.94 | 70.7% | 63.7% | No |
| 4 | `exg_otsu|open=small3|minA=0.1%|merge=default_close` | `5.56` | `3.70` | **86.19%** | 73.9% | 98.9% | 75.6% | 1.46 | 59.8% | 53.3% | No |
| 5 | `hsv|open=small3|minA=0.1%|merge=default_close` | `1.01` | `3.87` | **85.17%** | 74.9% | 98.9% | 73.7% | 1.43 | 61.9% | 56.3% | No |
| 6 | `hsv|open=default|minA=0.1%|merge=dilate_1pct` | `0.61` | `5.35` | **84.40%** | 71.1% | 95.5% | 75.1% | 1.97 | 72.6% | 65.5% | No |
| 7 | `exg_otsu|open=default|minA=0.1%|merge=dilate_1pct` | `4.87` | `5.66` | **84.14%** | 71.6% | 94.9% | 75.1% | 2.22 | 74.2% | 64.9% | No |
| 8 | `hsv|open=default|minA=0.1%|merge=default_close` | `1.11` | `3.83` | **82.86%** | 70.6% | 98.3% | 70.0% | 1.52 | 62.8% | 56.1% | No |
| 9 | `exgr_zero|open=small3|minA=0.1%|merge=default_close` | `3.51` | `3.61` | **81.59%** | 71.4% | 98.9% | 67.1% | 1.52 | 61.1% | 54.7% | No |
| 10 | `exg_otsu|open=default|minA=0.1%|merge=default_close` | `5.11` | `3.83` | **81.07%** | 68.3% | 96.6% | 68.1% | 1.61 | 63.4% | 55.2% | No |
| 11 | `exgr_zero|open=default|minA=0.1%|merge=dilate_1pct` | `3.29` | `5.21` | **80.56%** | 67.8% | 94.4% | 69.0% | 2.05 | 73.1% | 63.9% | No |
| 12 | `exgr_zero|open=default|minA=0.1%|merge=default_close` | `4.44` | `3.59` | **76.47%** | 63.9% | 96.1% | 60.1% | 1.54 | 63.2% | 55.3% | No |
| 13 | `hsv|open=small3|minA=0.3%|merge=dilate_1pct` | `0.53` | `2.90` | **72.12%** | 63.9% | 98.3% | 50.2% | 1.46 | 57.0% | 51.8% | No |
| 14 | `exg_otsu|open=small3|minA=0.3%|merge=dilate_1pct` | `4.86` | `2.90` | **70.84%** | 61.1% | 98.3% | 47.9% | 1.59 | 57.5% | 50.8% | No |
| 15 | **`hsv|open=small3|minA=0.3%|merge=default_close`** | `0.95` | `2.39` | **69.82%** | 62.1% | 98.9% | 45.5% | 1.28 | 49.6% | 45.9% | No |
| 16 | `exg_otsu|open=small3|minA=0.3%|merge=default_close` | `5.34` | `2.30` | **68.80%** | 61.1% | 98.9% | 43.7% | 1.33 | 48.6% | 43.6% | No |
| 17 | `exgr_zero|open=small3|minA=0.3%|merge=dilate_1pct` | `3.08` | `2.76` | **68.29%** | 59.8% | 97.2% | 44.1% | 1.50 | 57.2% | 50.7% | No |
| 18 | `hsv|open=default|minA=0.3%|merge=default_close` | `1.00` | `2.35` | **67.52%** | 59.6% | 98.3% | 41.8% | 1.34 | 50.8% | 45.6% | No |
| 19 | `hsv|open=default|minA=0.3%|merge=dilate_1pct` | `0.71` | `2.81` | **67.52%** | 59.1% | 95.5% | 44.1% | 1.51 | 58.3% | 52.9% | No |
| 20 | `exg_otsu|open=default|minA=0.3%|merge=dilate_1pct` | `4.58` | `3.11` | **67.52%** | 59.1% | 94.9% | 44.6% | 1.79 | 62.4% | 52.2% | No |
| 21 | `exgr_zero|open=small3|minA=0.3%|merge=default_close` | `3.53` | `2.29` | **66.75%** | 60.4% | 98.9% | 39.9% | 1.34 | 50.2% | 45.5% | No |
| 22 | `exg_otsu|open=default|minA=0.3%|merge=default_close` | `4.62` | `2.41` | **65.98%** | 58.6% | 96.6% | 40.4% | 1.43 | 52.7% | 44.7% | No |
| 23 | `exgr_zero|open=default|minA=0.3%|merge=default_close` | `4.57` | `2.30` | **63.43%** | 56.0% | 96.1% | 36.2% | 1.39 | 52.4% | 45.8% | No |
| 24 | `exgr_zero|open=default|minA=0.3%|merge=dilate_1pct` | `4.31` | `2.80` | **62.92%** | 56.8% | 94.4% | 36.6% | 1.63 | 61.1% | 52.7% | No |

---

## 4. Candidate Proposer Downstream Classification (`V1` Whole-Frame RF, `10×5` Image-Grouped OOF, `p=0.40`)

- **Candidate Proposer:** `hsv|open=small3|minA=0.3%|merge=default_close` (`536` proposals on `224` imgs = `2.39`/img; matched `IoU≥0.30` ROIs = `270`).

| Eval Set | OOF Macro-F1 (Fold Mean±SD) | Δ F1 vs Ref | OOF Raw Acc | OOF Bal Acc | `CropFP` `@0.65` | Conf Weed Rec | `Unknown` (`C / W`) | `Empty` (`<3%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Whole-Frame V1 (Ref, n=224)** | **92.73%** ± 4.15% | REF | 94.38% | 91.83% | **0.99%** | 69.0% | 9.4% (`95` / `115`) | 3.1% |
| **Candidate Matched ROIs (n=270)** | **89.88%** ± 4.75% | -2.85 pp | 92.37% | 89.68% | **0.74%** | 71.9% | 16.9% (`321` / `135`) | 0.7% |

---

## 5. Mixed-Class Case Study (`agri_0_1852.jpeg` — Candidate Proposer + Leave-One-Image-Out V1)

- **Proposals Generated:** `5` (previously `2` in Stage 1).
- **Proposal Recall (`IoU ≥ 0.30`):** Crop **`4/13`** (was `2/13`), Weed **`0/1`** (was `0/1`).
- **GT Crop ROIs (`n=13`):** `crop=1`, `weed(FP)=1`, `unknown=11`, `empty=0`.
- **Sole GT Weed ROI (`gt#13`):** best_proposal_IoU=`0.0` (`MISSED`), green_ratio=`2.89%`, raw_pred=`weed` (`conf=0.620`) → gated=`empty`.

---

## 6. Pre-Registered Stage 1b Gate Scorecard

| Gate | Threshold | Nested Outer / OOF Measured | Status |
| :---: | :--- | :--- | :---: |
| **K1** | `≥ 75.0%` | **`70.96%`** ± `8.08%` | **FAIL** |
| **K2a** | `≤ 2.00` | **`1.29`** | **PASS** |
| **K2b (raw)** | `≤ 50.0%` | **`49.6%`** (`<0.10` noise: `45.8%`) | **PASS** |
| **K3** | F1 drop `≤ 8.0 pp` | **`89.88%`** vs `92.73%` (`-2.85 pp`) | **PASS** |
| **K4** | `CropFP ≤ 2.00%` | **`0.74%`** | **PASS** |

> **Decision:** **`NO-GO (OUTER-FOLD K1 < 75%)`**
