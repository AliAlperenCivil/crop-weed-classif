# FloraScan — Robustness & Shortcut-Learning Stress Test Report *(FULL MODE — 10×5 CV, 200 perms)*

- **Model:** `FloraScan/flora_model.joblib` (read-only)
- **Test set:** `dataset_clean/test` (`57` images: `41 crop`, `16 weed`)
- **Extractor parity guard (`cv_service`):** PASS (`max_abs_diff = 0.00e+00`)

## 1. Stress Test Summary (`dataset_clean/test`, n=57)

| Scenario | Raw Acc (k/57) | Balanced Acc | Macro-F1 | Weed Recall | Unknown @0.65 | Confident Acc | Flip Rate | Mean Conf Δ | Δ Acc vs Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **baseline** (Original (sanity check)) | **94.74%** (54/57) | 90.62% | 93.06% | 81.25% | 8.8% (5) | 100.00% (52) | 0.0% | +0.0000 | +0.00 pts (+0) |
| **a1_soil_bright_+30** (Soil brightness +30%) | **96.49%** (55/57) | 93.75% | 95.48% | 87.50% | 5.3% (3) | 100.00% (54) | 1.8% | +0.0065 | +1.75 pts (+1) |
| **a2_soil_dark_-30** (Soil brightness -30%) | **96.49%** (55/57) | 93.75% | 95.48% | 87.50% | 5.3% (3) | 98.15% (54) | 1.8% | +0.0161 | +1.75 pts (+1) |
| **a3_soil_wet** (Wet soil (V×0.60, S×1.25+10)) | **96.49%** (55/57) | 95.66% | 95.66% | 93.75% | 8.8% (5) | 98.08% (52) | 5.3% | +0.0282 | +1.75 pts (+1) |
| **a4_soil_blur** (Soil Gaussian blur (σ=3)) | **96.49%** (55/57) | 93.75% | 95.48% | 87.50% | 15.8% (9) | 97.92% (48) | 1.8% | +0.0561 | +1.75 pts (+1) |
| **b1_plant_removed** (Plant removed (descriptive)) | **28.07%** (16/57) | 50.00% | 21.92% | 100.00% | 73.7% (42) | 53.33% (15) | 77.2% | +0.4531 | -66.67 pts (-38) |
| **c1_zoom_in_20** (Zoom-in 20% (center 80% crop)) | **94.74%** (54/57) | 90.62% | 93.06% | 81.25% | 12.3% (7) | 98.00% (50) | 0.0% | +0.0065 | +0.00 pts (+0) |
| **c2_zoom_in_30** (Zoom-in 30% (center 70% crop)) | **91.23%** (52/57) | 84.38% | 87.87% | 68.75% | 12.3% (7) | 96.00% (50) | 3.5% | +0.0146 | -3.51 pts (-2) |
| **c3_zoom_out_20** (Zoom-out 20% (reflect pad)) | **92.98%** (53/57) | 89.41% | 90.95% | 81.25% | 12.3% (7) | 98.00% (50) | 1.8% | +0.0324 | -1.75 pts (-1) |

## 2. Soil Perturbation Mask-Stability Check (a1–a4)

Verifies that soil-only perturbations left plant green mask (`green_ratio`, `contour_count`) unchanged:

| Scenario | Median |Δ `green_ratio`| | Max |Δ `green_ratio`| | Median |Δ `contour_count`| | Status |
| :--- | ---: | ---: | ---: | :---: |
| `a1_soil_bright_+30` | 0.00104 | 0.01666 | 1.00 | ✅ OK |
| `a2_soil_dark_-30` | 0.00092 | 0.01672 | 1.00 | ✅ OK |
| `a3_soil_wet` | 0.00153 | 0.02325 | 3.00 | ✅ OK |
| `a4_soil_blur` | 0.00000 | 0.00012 | 0.00 | ✅ OK |

## 3. Plant-Removed Production Model Behavior (`b1_plant_removed` — Descriptive Only)

> Because removing green pixels sets `green_ratio=0, contour_count=0, area=0` (out-of-distribution for the production RF), this table is purely descriptive; shortcut evidence comes from the **(b2) probe** below.

- Predicted at `threshold=0.65`: `crop = 0`, `weed = 15`, `unknown = 42`
- Raw argmax accuracy: `28.07%` (16/57) | Balanced accuracy: `50.00%`

## 4. Background-Only Shortcut Probe (`b2`, all 281 unique images)

A separate balanced RF (`max_depth=6`, `class_weight='balanced'`) evaluated with repeated 5-fold CV and permutation testing:

| Input | Features | Balanced Acc (mean ± std) | ROC-AUC (mean ± std) | Permuted 5-Fold AUC | Permutation p-value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Plant removed (b1)** | 6 bg features (H/S/V, GLCM, HOG) | 83.02% ± 4.94% | **0.9026** ± 0.0446 | 0.9127 | **0.0050** |
| **Original image (Ref 1)** | 6 whole-frame features (H/S/V, GLCM, HOG) | 85.20% ± 5.51% | **0.9609** ± 0.0283 | 0.9585 | **0.0050** |
| **Original image (Ref 2)** | All 9 features | 92.91% ± 4.42% | **0.9923** ± 0.0100 | 0.9888 | **0.0050** |

## 5. Camera Distance / Scale Test Confound Check (`c1–c3`)

| Scenario | Raw Acc | Balanced Acc | Flip Rate | `plant_cropped_out` (`gr < 0.5×orig`) | Preds (`crop/weed/unk`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `c1_zoom_in_20` | 94.74% (54/57) | 90.62% | 0.0% | 0/57 | 41 / 9 / 7 |
| `c2_zoom_in_30` | 91.23% (52/57) | 84.38% | 3.5% | 0/57 | 42 / 8 / 7 |
| `c3_zoom_out_20` | 92.98% (53/57) | 89.41% | 1.8% | 0/57 | 37 / 13 / 7 |

## 6. Phase 2(a) Decision Gate Flags (Pre-Registered Thresholds — Read-Only)

| Criterion | Measured Value | Flag |
| :--- | :--- | :---: |
| (b2) Probe Balanced Acc / ROC-AUC (p-value) | `83.02%` / `0.9026` (`p=0.0050`) | ❌ Gerekli |
| (a1–a4) Worst soil accuracy drop vs baseline | `-1` images (`a1_soil_bright_+30`) | ✅ Gerek yok |
| (a1–a4) Worst soil flip rate | `5.3%` (`a3_soil_wet`) | ✅ Gerek yok |

**Gate 2(a) Automatic Recommendation:** `RECOMMEND_MASKED_FEATURES` *(diagnostic text only; no production file modified)*.
