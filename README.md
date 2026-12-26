# Crop–Weed Classification using Classical Image Processing and Machine Learning

This project focuses on classifying crop and weed images using classical image processing and traditional machine learning techniques.

## Overview
The goal of this study is to distinguish crops from weeds in agricultural field images by extracting compact hand-crafted morphological, color, texture, and edge features and applying classical classifiers suitable for resource-constrained edge hardware (e.g., Raspberry Pi 4B).

No deep learning methods are used in this project.

## Dataset Preparation (`dataset_clean`)
The open-source Kaggle agricultural archive (`1,300` images) contains pre-generated rotated, flipped, shifted, and brightness-adjusted copies derived from a smaller set of original photographs. During data curation, duplicate augmented copies were deduplicated into **281 unique field photographs** (`203 crop`, `78 weed`) and **34 verified mislabeled samples** were corrected prior to stratified 80/20 splitting (`224 train` / `57 test`, `random_state=42`).

For zero-shot external generalization testing (never used during training or tuning), **300 unique weed images** (15 species × 20 unique samples) from **CottonWeedID15** *(Chen et al., 2022)* are evaluated.

## Feature Extraction (`V1` — Plant-Masked HSV Color + 4-Direction GLCM)
Each image is resized to `128×128` and converted into a 9-dimensional hybrid feature vector:
1. **Plant-Masked HSV Color Means (`h_mean, s_mean, v_mean`):** Computed strictly inside the green plant mask (`mask > 0`, `< 16 px` fallback to `0.0`) to eliminate background soil-color dependence.
2. **Green Pixel Ratio (`green_ratio`):** Ratio of green plant pixels in the HSV band (`[35, 40, 40]`–`[85, 255, 255]`).
3. **Morphological Contours (`contour_count, area`):** External contour count and total green canopy area.
4. **4-Direction Symmetric GLCM Texture (`contrast, homogeneity`):** Averaged across `[0, pi/4, pi/2, 3*pi/4]` for rotation invariance.
5. **HOG Edge Gradients (`hog_mean`):** Mean Histogram of Oriented Gradients descriptor.

## Background Soil-Color Shortcut Discovery & Solution (`V0` → `V1`)
Diagnostic robustness testing on the curated dataset revealed a classic **background shortcut-learning** issue when whole-frame HSV averages (`V0`) were used:
- **Root Cause:** Crop photos in the source dataset are predominantly captured over warm reddish-brown clay soil (`Hue ≈ 17.8`), whereas weed photos appear more frequently over cooler greyish soil (`Hue ≈ 43.7`).
- **Evidence:**
  1. **Plant-Removed Probe (`M == 0`):** Pure soil pixels alone (with every green plant pixel removed) discriminated `crop` vs. `weed` with **`80.12%` balanced accuracy (`0.9019` ROC-AUC)**.
  2. **Soil-Hue Counterfactual Stress Test (`hue_class_swap`):** Swapping only soil Hue between crop and weed profiles flipped **`12.3%` (`7/57`)** of whole-frame `V0` predictions.
  3. **External Field Generalization (`CottonWeedID15`):** Whole-frame `V0` achieved only **`44.0%` (`132/300`)** weed recall on unseen weed species over different soils.
- **Solution Evaluated (`V0` vs. `V1` vs. `V2`):** Computing HSV color statistics exclusively inside the plant mask (`V1`) while retaining whole-frame 4-direction GLCM + HOG (preserving leaf–soil boundary contrast, which fully masked `V2` lost on smooth broadleaf weeds):

| Feature Variant | Design | 10×5 CV Acc (281) | Holdout (57) / Crop Rec | `hue_class_swap` Flip | `CottonWeedID15` (300) Raw / Conf | McNemar vs. `V0` |
| :--- | :--- | ---: | :---: | ---: | :---: | ---: |
| `V0` | Whole-frame HSV + GLCM + HOG | 95.13% ± 2.70% | 94.74% / 97.6% | 12.3% (7/57) | 44.0% / 28.3% | REF |
| **`V1` (Selected)** | **Plant-masked HSV**, whole-frame GLCM+HOG | **95.38% ± 2.83%** | **94.74% / 100.0%** | **0.0% (0/57)** | **66.0% / 48.0%** | **`p < 0.0001`** |
| `V2` | Fully masked HSV + GLCM + HOG | 95.70% ± 2.73% | 98.25% / 100.0% | 1.8% (1/57) | 55.3% / 30.0% | `p = 0.0001` |

## Models & Benchmark Results (`V1`, `dataset_clean`)
Four classical classifiers are evaluated on the exact same `V1` 9-dimensional feature vector:

| Model | Test Accuracy (57 imgs) | Macro-F1 (Test) | 10×5 Repeated CV (281 imgs) | CV Confident Acc (`≥ 0.65`) | `CottonWeedID15` External Weed Recall (300 imgs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(selected)* | **94.74%** (54/57) | 93.06% | **95.38% ± 2.83%** | **98.29%** (`8.4%` unknown) | **66.00%** (`198/300`) |
| Gradient Boosting | 96.49% (55/57) | 95.48% | 94.56% ± 2.86% | 95.51% (`1.9%` unknown) | 59.33% (`178/300`) |
| Logistic Regression | 91.23% (52/57) | 88.44% | 91.49% ± 3.09% | 93.40% (`5.8%` unknown) | 53.00% (`159/300`) |
| SVM (RBF) | 84.21% (48/57) | 81.45% | 81.14% ± 3.88% | N/A | 37.67% (`113/300`) |

Random Forest (`V1`, `n_estimators=200, max_depth=10`, `5,408` total tree nodes, `~514 KB`) summary:
- **Crop Protection & Safety Gate:** **`100.00%`** crop recall (`41/41`, zero crops misclassified as weed) on the independent test set; all 3 raw borderline weed errors (`agri_0_3143`, `agri_0_8095`, `agri_0_8140`) fall below the `0.65` confidence gate (`52.5%`, `61.0%`, `54.5%`), yielding **`100.00%` (`52/52`)** confident decision accuracy.
- **Generalization Stability:** 10×5 CV **`95.38% ± 2.83%`**, Train 5-Fold CV `93.76%`, OOB **`94.20%`**, Training Accuracy `100.00%`.
- **Hyperparameter & Augmentation Audits:** 64-config train-only 10×5 CV confirmed no statistically significant improvement over `max_depth=10` (Nadeau–Bengio `p = 0.932`, realized mean tree depth `6.33`); fold-internal photometric augmentation was non-significant on CV (`p = 0.660`) and reduced external `CottonWeedID15` recall (`66.0% → 62.0%`), so it was not adopted.

Detailed experimental reports:
- [reports/masked_features_ab.md](reports/masked_features_ab.md)
- [reports/external_cottonweed_comparison.md](reports/external_cottonweed_comparison.md)
- [reports/robustness_stress_test.md](reports/robustness_stress_test.md)
- [reports/hyperparam_sensitivity_v1.md](reports/hyperparam_sensitivity_v1.md)

## Visualizations (`V1`, Curated `dataset_clean`)

### 4-Model Confusion Matrices (`n = 57` Test Split)
![V1 Confusion Matrices for All 4 Classifiers](assets/v1_confusion_matrices.png)

*(Individual per-model 300 DPI confusion matrices are also provided in [assets/cm_rf.png](assets/cm_rf.png), [assets/cm_gb.png](assets/cm_gb.png), [assets/cm_lr.png](assets/cm_lr.png), and [assets/cm_svm.png](assets/cm_svm.png).)*

### Soil-Color Shortcut Mitigation (`V0` vs. `V1` vs. `V2`)
![V0 vs V1 vs V2 Feature Masking Comparison](assets/v0_v1_v2_comparison.png)

### External Zero-Shot Generalization (`CottonWeedID15`, 15 Species, `n = 300`)
![CottonWeedID15 Per-Species Recall V0 vs V1](assets/cottonweed15_per_species.png)

### Random Forest (`V1`) Borderline Test Errors (All Caught by `< 0.65` Safety Gate)
![Random Forest V1 Borderline Errors](assets/rf_v1_borderline_errors.png)

## Dataset Directory Structure
The default dataset directory is `archive/agri_data/dataset_clean/` (built from `archive/agri_data/data/` via `python tools/build_dataset_clean.py`):

```
dataset_clean/
├── train/
│   ├── crop/   (162 unique images)
│   └── weed/   (62 unique images)
└── test/
    ├── crop/   (41 unique images)
    └── weed/   (16 unique images)
```

A custom dataset path can be specified via `--dataset <path>` or the `DATASET_PATH` environment variable.

## How to Run

```bash
# 1. Build deduplicated, label-cleaned dataset (281 unique field photos)
python tools/build_dataset_clean.py

# 2. Train & evaluate all 4 classifiers on dataset_clean (V1 features)
python classification.py

# 3. Run robustness stress tests & hyperparameter sensitivity analysis
python tools/stress_test_robustness.py --save-examples
python tools/hyperparam_sensitivity.py

# 4. Run masked-feature A/B experiment (V0 vs V1 vs V2) & external CottonWeedID15 benchmark
python tools/ab_masked_features.py
python tools/compare_external_weed.py

# 5. Regenerate all 300 DPI README figures in assets/
python tools/generate_readme_figures.py
```

## Contributors
- **Ali Alperen Civil** ([@AliAlperenCivil](https://github.com/AliAlperenCivil)) — Feature engineering, model benchmarking, and experimental validation
- **Emir Can Akköylü** ([@emir-Can-Ak](https://github.com/emir-Can-Ak)) — Project Researcher