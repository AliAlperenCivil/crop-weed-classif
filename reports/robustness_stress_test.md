# FloraScan — Robustness & Shortcut-Learning Stress Test Report *(FULL MODE — 10×5 CV, 200 perms)*

- **Model:** `FloraScan/flora_model.joblib` (read-only)
- **Test set:** `dataset_clean/test` (`57` images: `41 crop`, `16 weed`)
- **Extractor parity guard (`cv_service`):** PASS (`max_abs_diff = 0.00e+00`)

## 1. Stress Test Summary (`dataset_clean/test`, n=57)

| Scenario | Raw Acc (k/57) | Balanced Acc | Macro-F1 | Weed Recall | Unknown @0.65 | Confident Acc | Flip Rate | Mean Conf Δ | Δ Acc vs Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **baseline** (Original (sanity check)) | **94.74%** (54/57) | 92.53% | 93.35% | 87.50% | 10.5% (6) | 100.00% (51) | 0.0% | +0.0000 | +0.00 pts (+0) |
| **a1_soil_bright_+30** (Soil brightness +30%) | **94.74%** (54/57) | 92.53% | 93.35% | 87.50% | 8.8% (5) | 100.00% (52) | 0.0% | +0.0174 | +0.00 pts (+0) |
| **a2_soil_dark_-30** (Soil brightness -30%) | **98.25%** (56/57) | 96.88% | 97.78% | 93.75% | 8.8% (5) | 98.08% (52) | 3.5% | +0.0627 | +3.51 pts (+2) |
| **a3_soil_wet** (Wet soil (V×0.60, S×1.25+10)) | **92.98%** (53/57) | 93.22% | 91.62% | 93.75% | 7.0% (4) | 96.23% (53) | 5.3% | +0.1042 | -1.75 pts (-1) |
| **a4_soil_blur** (Soil Gaussian blur (σ=3)) | **92.98%** (53/57) | 87.50% | 90.53% | 75.00% | 17.5% (10) | 97.87% (47) | 5.3% | +0.0673 | -1.75 pts (-1) |
| **b1_plant_removed** (Plant removed (descriptive)) | **56.14%** (32/57) | 63.80% | 55.65% | 81.25% | 86.0% (49) | 87.50% (8) | 42.1% | +0.3684 | -38.60 pts (-22) |
| **c1_zoom_in_20** (Zoom-in 20% (center 80% crop)) | **92.98%** (53/57) | 87.50% | 90.53% | 75.00% | 5.3% (3) | 94.44% (54) | 5.3% | +0.0027 | -1.75 pts (-1) |
| **c2_zoom_in_30** (Zoom-in 30% (center 70% crop)) | **91.23%** (52/57) | 84.38% | 87.87% | 68.75% | 5.3% (3) | 92.59% (54) | 7.0% | +0.0164 | -3.51 pts (-2) |
| **c3_zoom_out_20** (Zoom-out 20% (reflect pad)) | **92.98%** (53/57) | 91.31% | 91.31% | 87.50% | 7.0% (4) | 96.23% (53) | 5.3% | +0.0334 | -1.75 pts (-1) |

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

- Predicted at `threshold=0.65`: `crop = 7`, `weed = 1`, `unknown = 49`
- Raw argmax accuracy: `56.14%` (32/57) | Balanced accuracy: `63.80%`

## 4. Background-Only Shortcut Probe (`b2`, all 281 unique images)

A separate balanced RF (`max_depth=6`, `class_weight='balanced'`) evaluated with repeated 5-fold CV and permutation testing:

| Input | Features | Balanced Acc (mean ± std) | ROC-AUC (mean ± std) | Permuted 5-Fold AUC | Permutation p-value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Plant removed (b1)** | 6 bg features (H/S/V, GLCM, HOG) | 89.27% ± 4.72% | **0.9654** ± 0.0273 | 0.9668 | **0.0050** |
| **Original image (Ref 1)** | 6 whole-frame features (H/S/V, GLCM, HOG) | 89.77% ± 4.51% | **0.9706** ± 0.0195 | 0.9692 | **0.0050** |
| **Original image (Ref 2)** | All 9 features | 91.46% ± 4.87% | **0.9883** ± 0.0113 | 0.9874 | **0.0050** |

## 5. Camera Distance / Scale Test Confound Check (`c1–c3`)

| Scenario | Raw Acc | Balanced Acc | Flip Rate | `plant_cropped_out` (`gr < 0.5×orig`) | Preds (`crop/weed/unk`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `c1_zoom_in_20` | 92.98% (53/57) | 87.50% | 5.3% | 0/57 | 44 / 10 / 3 |
| `c2_zoom_in_30` | 91.23% (52/57) | 84.38% | 7.0% | 0/57 | 45 / 9 / 3 |
| `c3_zoom_out_20` | 92.98% (53/57) | 91.31% | 5.3% | 0/57 | 39 / 14 / 4 |

## 6. Phase 2(a) Decision Gate Flags (Pre-Registered Thresholds — Read-Only)

| Criterion | Measured Value | Flag |
| :--- | :--- | :---: |
| (b2) Probe Balanced Acc / ROC-AUC (p-value) | `89.27%` / `0.9654` (`p=0.0050`) | ❌ Gerekli |
| (a1–a4) Worst soil accuracy drop vs baseline | `1` images (`a3_soil_wet`) | ✅ Gerek yok |
| (a1–a4) Worst soil flip rate | `5.3%` (`a3_soil_wet`) | ✅ Gerek yok |

**Gate 2(a) Automatic Recommendation:** `RECOMMEND_MASKED_FEATURES` *(diagnostic text only; no production file modified)*.
