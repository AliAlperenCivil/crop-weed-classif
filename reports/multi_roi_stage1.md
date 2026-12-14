# Stage 1 Report — Non-Deep-Learning Multi-ROI + V1 Diagnostics

> **Strict Isolation Guarantee:** Evaluated solely on `dataset_clean/train` (`n = 224` images, `391` YOLO GT boxes). The `57`-image holdout test split was **never loaded or inspected**. Production models, `FloraScan` code, `main` branch, and `DECISIONS.md` remain completely untouched.

## 0. Audit & Parity Guards

- **V1 Parity Guard (`robustness_common` vs `FloraScan/backend/services/cv_service.py`):** PASS (`max_abs_diff = 0.00e+00`)
- **Train Split Audit:** `224` images (`162 crop`, `62 weed`), `391` total GT boxes (`315 crop`, `76 weed`)
- **Multi-Box & Corrected Images in Train:** `46` multi-box images (`213` GT boxes), `29` label-corrected images (single-class GT boxes synced to `manifest.final_label`), `1` mixed-class image (`agri_0_1852.jpeg`)
- **CV Protocol:** `10×5` Repeated Stratified **Image-Grouped** CV (`50` folds; all ROIs from the same source image strictly stay in the same fold — zero ROI leakage).

---

## 1. Pre-Registered Stage 1 Go / No-Go Summary

| Gate | Metric (224-Train Only) | Pre-Registered Threshold | Measured (Stage 1) | Stage 1 Status |
| :---: | :--- | :--- | :--- | :---: |
| **K1** | Multi-Contour GT Recall (`IoU ≥ 0.30`) | `≥ 75.0%` | **`67.52%`** (`264/391`) | **NO-GO** |
| **K2a** | Mean Overlapping Contours per Hit GT | `≤ 2.00` | **`1.34`** (`IoU≥0.30`: `1.00`) | **PASS** |
| **K2b** | Unmatched Proposal Rate (`IoU < 0.30`) | `≤ 50.0%` | **`50.76%`** (`IoU<0.10` noise: `45.63%`) | **NO-GO** |
| **K3 (Stage 1)** | GT ROI Macro-F1 vs Whole-Frame V1 (`p=0.40`) | Drop `≤ 8.0 pp` (if exceeded → Stage 2 retrain needed) | **`88.60%`** vs `92.73%` (`-4.13 pp`) | **PASS (No Retrain Needed)** |
| **K4 (Stage 1)** | GT ROI `CropFP` `@ 0.65` (`p=0.40`) | `≤ 2.00%` (if exceeded → Stage 2 retrain needed) | **`1.17%`** (`37/3150` OOF crops) | **PASS** |

> **Stage 1 Verdict:** `NO-GO (PROPOSER FAILED K1/K2)` — OpenCV multi-contour region proposer failed pre-registered K1/K2 gates on 224-train; retraining RF alone cannot fix missing or over-fragmented proposals.

---

## 2. Region Proposal Quality (K1 / K2): Multi-Contour vs Single-Contour vs 3×3 Grid

| Proposer | Proposals (avg/img) | GT Recall `IoU≥0.30` | GT Recall `IoU≥0.50` | Single-Box Rec | Multi-Box Rec | Crop / Weed Rec (`0.30`) | Mean Split (`ov / 0.30`) | Unmatched Props (`<0.30` / `<0.10`) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Single Largest Contour (Current robot_edge)** | `224` (`1.00`) | **56.52%** (`221/391`) | 50.90% | 98.3% (`175/178`) | 21.6% (`46/213`) | 52.1% / 75.0% | 1.00 / 1.00 | 3.6% / 1.3% |
| **Multi-Contour (All Significant)** | `526` (`2.35`) | **67.52%** (`264/391`) | 59.59% | 98.3% (`175/178`) | 41.8% (`89/213`) | 63.2% / 85.5% | 1.34 / 1.00 | 50.8% / 45.6% |
| **Baseline B: 3×3 Grid (Active ≥3% Green)** | `1557` (`6.95`) | **19.18%** (`75/391`) | 5.63% | 17.4% (`31/178`) | 20.7% (`44/213`) | 13.0% / 44.7% | 4.52 / 1.11 | 94.7% / 37.4% |

- **Why Multi-Contour Missed `127` GT Boxes (`IoU < 0.30`):** `101` zero-overlap (small/faint plants deleted by `MORPH_OPEN` or `min_area=0.3%`), `15` merged into a `>2×` larger contour (touching plants / `MORPH_CLOSE` fusion), `11` partial/fragmented (`0 < IoU < 0.30`).
- **3×3 Grid Coverage Note:** Active cells (`green_ratio ≥ 3%`) = `1557/2016` (`6.95`/img); GT centers falling inside an active cell = **`92.07%`** (`360/391`), but `2.6%` of active tiles have **zero overlap** with any GT box.

---

## 3. Classification on Cropped ROIs Using Current Whole-Frame V1 RF (Zero-Leakage 10×5 Image-Grouped OOF)

> Every fold trains `V1 RF` strictly on whole training-fold frames (`~179` imgs) and evaluates on validation-fold ROIs (`0` image overlap). Threshold = `0.65`, green gate = `3%`. `Unknown` class breakdown (`crop / weed`) is reported explicitly.

| Eval Set | OOF Macro-F1 (Fold Mean±SD) | Δ F1 vs Whole | OOF Raw Acc | OOF Bal Acc | `CropFP` `@0.65` | Conf Weed Rec | `Unknown` Rate (`C / W`) | `Empty` (`<3%`) | Prod Model In-Sample F1 *(info only)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Whole-Frame V1 (Ref, n=224)** | **92.73%** ± 4.15% | REF | 94.38% | 91.83% | **0.99%** | 69.0% | 9.4% (`95` / `115`) | 3.1% | 100.00% |
| **GT ROIs (`p=0.10`, n=391)** | **86.81%** ± 4.79% | -5.92 pp | 92.12% | 84.98% | **0.67%** | 56.2% | 18.1% (`498` / `211`) | 0.8% | 90.83% |
| **GT ROIs (`p=0.25`, n=391)** | **88.41%** ± 5.43% | -4.32 pp | 92.48% | 88.79% | **1.08%** | 64.3% | 22.9% (`704` / `190`) | 1.8% | 92.21% |
| **GT ROIs (`p=0.40`, n=391)** | **88.60%** ± 6.06% | -4.13 pp | 92.15% | 89.69% | **1.17%** | 70.3% | 23.5% (`788` / `129`) | 2.3% | 93.77% |
| **GT ROIs (`p=0.60`, n=391)** | **87.47%** ± 6.56% | -5.26 pp | 91.13% | 89.40% | **0.86%** | 72.4% | 23.9% (`820` / `116`) | 3.8% | 92.42% |
| **OpenCV Matched ROIs (`p=0.10`, n=259)** | **87.07%** ± 5.94% | -5.66 pp | 91.39% | 83.97% | **0.36%** | 53.7% | 11.4% (`77` / `217`) | 0.0% | 92.22% |
| **OpenCV Matched ROIs (`p=0.25`, n=259)** | **91.01%** ± 5.32% | -1.72 pp | 93.67% | 89.48% | **0.41%** | 65.7% | 12.3% (`141` / `177`) | 0.4% | 96.85% |
| **OpenCV Matched ROIs (`p=0.40`, n=259)** | **91.50%** ± 4.45% | -1.22 pp | 93.90% | 90.20% | **0.36%** | 72.3% | 14.1% (`231` / `133`) | 0.4% | 98.45% |
| **OpenCV Matched ROIs (`p=0.60`, n=259)** | **90.73%** ± 4.60% | -1.99 pp | 93.09% | 90.27% | **0.62%** | 73.8% | 15.0% (`264` / `124`) | 0.4% | 96.95% |
| **Baseline B: 3×3 Grid Active Tiles (n=1517)** | **79.82%** ± 4.50% | -12.91 pp | 87.57% | 77.32% | **0.57%** | 41.3% | 18.5% (`1747` / `1052`) | 0.0% | 82.04% |

---

## 4. Feature-Shift Diagnostics (Whole Frame vs Padded GT ROIs)

| Padding | Mean 9-Feature KS Stat ↓ | Mean \|SMD\| ↓ | `green_ratio` Med (Whole → ROI) | `area` Med (Whole → ROI) | `contour_count` Med (Whole → ROI) | `contrast` Med (Whole → ROI) | `hog_mean` Med (Whole → ROI) |
| :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`p=0.10`** | **`0.194`** | `0.390` | `0.250` → `0.223` | `3809` → `3478` | `7.0` → `5.0` | `1070.7` → `658.5` | `0.158` → `0.157` |
| **`p=0.25`** | **`0.184`** | `0.373` | `0.250` → `0.170` | `3809` → `2620` | `7.0` → `5.0` | `1070.7` → `712.3` | `0.158` → `0.157` |
| **`p=0.40`** | **`0.173`** | `0.346` | `0.250` → `0.154` | `3809` → `2236` | `7.0` → `6.0` | `1070.7` → `786.3` | `0.158` → `0.158` |
| **`p=0.60`** | **`0.161`** | `0.305` | `0.250` → `0.143` | `3809` → `2022` | `7.0` → `6.0` | `1070.7` → `830.4` | `0.158` → `0.158` |

### 4b. Detailed 9-Feature Shift at Lowest-Shift Padding (`p=0.60`)

| Feature | Whole Mean ± SD | ROI Mean ± SD | Whole Median | ROI Median | SMD | KS Stat | KS p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `h_mean` | 55.621 ± 5.479 | 54.672 ± 5.473 | 55.729 | 54.420 | -0.173 | `0.092` | `1.64e-01` |
| `s_mean` | 91.734 ± 21.048 | 82.729 ± 22.174 | 88.308 | 78.940 | -0.417 | `0.256` | `1.01e-08` |
| `v_mean` | 171.959 ± 17.321 | 174.102 ± 15.997 | 175.680 | 177.680 | +0.129 | `0.060` | `6.59e-01` |
| `green_ratio` | 0.257 ± 0.158 | 0.199 ± 0.160 | 0.250 | 0.143 | -0.365 | `0.233` | `2.67e-07` |
| `contour_count` | 24.062 ± 42.725 | 17.054 ± 34.199 | 7.000 | 6.000 | -0.181 | `0.114` | `4.42e-02` |
| `area` | 3977.915 ± 2670.723 | 3060.988 ± 2638.721 | 3809.250 | 2021.500 | -0.345 | `0.232` | `3.16e-07` |
| `contrast` | 1139.768 ± 475.775 | 920.249 ± 493.217 | 1070.721 | 830.356 | -0.453 | `0.197` | `2.48e-05` |
| `homogeneity` | 0.063 ± 0.019 | 0.072 ± 0.024 | 0.062 | 0.072 | +0.420 | `0.152` | `2.45e-03` |
| `hog_mean` | 0.159 ± 0.003 | 0.158 ± 0.003 | 0.158 | 0.158 | -0.264 | `0.108` | `6.50e-02` |

---

## 5. Mixed-Class Train Case Study (`agri_0_1852.jpeg` — Leave-One-Image-Out V1, `p=0.40`)

- **Ground Truth:** `13` crop boxes + `1` weed box (`14` total); OpenCV produced `2` contours.
- **Proposal Recall (`IoU ≥ 0.30`):** Crop `2/13`, Weed `0/1`.
- **GT Crop ROIs (`n=13`):** `crop=1`, `weed(FP)=1`, `unknown=11`, `empty=0`.
- **Sole GT Weed ROI (`gt#13`):** best_proposal_IoU=`0.0` (`MISSED`), green_ratio=`2.89%`, raw_pred=`weed` (`conf=0.620`) → gated=`empty`.
