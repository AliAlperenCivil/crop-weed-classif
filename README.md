# Crop–Weed Classification using Classical Image Processing and Machine Learning

This project focuses on classifying crop and weed images using classical image processing and traditional machine learning techniques.

## Overview
The goal of this study is to distinguish crops from weeds in agricultural images by extracting hand-crafted features and applying classical classifiers.

No deep learning methods are used in this project.

## Feature Extraction
The following features are extracted from each image:
- Color features in HSV color space  
- Contour-based features  
- Texture features using GLCM  
- Edge and gradient features using HOG  

## Models
The following machine learning models are evaluated:
- Random Forest  
- Support Vector Machine (RBF kernel)  
- Logistic Regression  
- Gradient Boosting  

## Evaluation
- Stratified Train/Test split (`80/20`, `random_state=42`) on deduplicated, label-cleaned unique field photographs (`dataset_clean`)
- 5-fold cross-validation on `train` and 10×5 repeated stratified cross-validation across all 281 unique photographs
- 4-direction averaged GLCM (`angles=[0, pi/4, pi/2, 3*pi/4]`) for rotation-invariant texture features
- Confusion matrices are visualized and misclassified samples are saved for inspection

### Clean Benchmark (`dataset_clean` — Zero-Leakage, 4-Direction GLCM, V1 Plant-Masked HSV Color)
Raw `agri_data` (1,300 images) contains 2–18 augmented clones per original photograph (crop ~3×, weed ~6–9×, up to 18×) and 34 verified label errors. Deduplicating to **281 unique field photographs** (`203 crop`, `78 weed`; `224 train / 57 test`), applying 4-direction GLCM, and computing HSV color means strictly inside the green plant mask (`V1` — eliminating the soil-hue shortcut) yields:

| Model | Test Accuracy (57 imgs) | Macro-F1 (Test) | Full 10×5 Repeated CV | CottonWeedID15 External Weed Recall (300 imgs) |
| :--- | ---: | ---: | ---: | ---: |
| **Random Forest** *(production)* | **94.74%** (54/57) | 93.06% | **95.38% ± 2.83%** | **66.00%** (198/300, vs 44.0% V0, `p < 0.0001`) |
| Gradient Boosting | 96.49% (55/57) | 95.48% | 94.56% ± 2.86% | 59.33% |
| Logistic Regression | 91.23% (52/57) | 88.44% | 91.49% ± 3.09% | 53.00% |
| SVM (RBF) | 84.21% (48/57) | 81.45% | 81.14% ± 3.88% | 37.67% |

Random Forest (`V1`) overfitting & calibration summary on `dataset_clean`:
- **Test Accuracy:** 94.74% (54/57) — **100.00%** crop recall (`41/41`), **100.00%** accuracy (`52/52`) on predictions above the 0.65 confidence threshold (`8.8%` abstained as `unknown`)
- **Full 10×5 Repeated CV:** 95.38% ± 2.83%
- **Train 5-Fold CV:** 93.76%
- **Out-of-Bag (OOB) Estimate:** 94.20%
- **Training Set Accuracy:** 100.00%
- **Soil-Hue Counterfactual (`hue_class_swap`):** `0.0%` flip rate (`0/57`, down from `12.3%` in whole-frame `V0`)

Detailed ablation & external generalization reports: [reports/masked_features_ab.md](reports/masked_features_ab.md), [reports/external_cottonweed_comparison.md](reports/external_cottonweed_comparison.md), and [reports/leaky_vs_clean_comparison.md](reports/leaky_vs_clean_comparison.md).

### Legacy Benchmark (`dataset_final-leak` — Pre-Audit Baseline, Git tag `v1-leaky-baseline`)
> **Audit Note:** The original BM331 benchmark below was evaluated on `dataset_final` (`1,041 train / 259 test`, 1-direction GLCM), where **93.8%** of test images had near-duplicate clones in `train` and **34 labels** (8 in `test`, 26 in `train`) were mislabeled. It is retained here solely as a transparent historical baseline (`git tag v1-leaky-baseline`).

- **Test Accuracy (`-leak`):** 96.91% (251/259)
- **5-Fold Cross-Validation (`-leak`):** 96.64% (Fold accuracies: `[0.9569, 0.9712, 0.9567, 0.9712, 0.9760]`)
- **Out-of-Bag (OOB) Estimate (`-leak`):** 97.21%
- **Training Set Accuracy (`-leak`):** 99.81%

## Visualization
The following visualizations provide insights into model performance and common misclassification cases.

### Confusion Matrix (Random Forest)
![Random Forest Confusion Matrix](assets/rf_confusion_matrix.jpeg)

### Misclassified Samples

**Weed classified as Crop**  
![Weed as Crop](assets/rf_weed_as_crop.jpg)

**Crop classified as Weed**  
![Crop as Weed](assets/rf_crop_as_weed.jpg)

## Dataset
The default dataset directory is `archive/agri_data/dataset_clean/` (generated from raw `archive/agri_data/data/` via `python tools/build_dataset_clean.py`):

```
dataset_clean/
├── train/
│   ├── crop/
│   └── weed/
└── test/
    ├── crop/
    └── weed/
```

A custom dataset path can be specified via `--dataset <path>` or the `DATASET_PATH` environment variable (e.g., `--dataset archive/agri_data/dataset_final` to reproduce the legacy `-leak` split).

## Output
Misclassified samples from the Random Forest model are saved in the `misclassified_examples/` directory, and confusion matrices are saved to `confusion_matrices.png`.

## How to Run

```bash
# 1. Build deduplicated, label-cleaned dataset
python tools/build_dataset_clean.py

# 2. Train & evaluate all 4 classifiers on dataset_clean
python classification.py

# 3. Run 4-scenario leaky vs. clean comparison report
python tools/compare_leaky_vs_clean.py

# 4. Run read-only robustness stress tests & hyperparameter sensitivity analysis
python tools/stress_test_robustness.py --save-examples
python tools/hyperparam_sensitivity.py

# 5. Run masked-feature A/B experiment (V0 vs V1 vs V2) & external CottonWeedID15 benchmark
python tools/ab_masked_features.py
python tools/compare_external_weed.py
```
