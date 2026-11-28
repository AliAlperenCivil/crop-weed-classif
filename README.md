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

### Clean Benchmark (`dataset_clean` — Zero-Leakage, 4-Direction GLCM)
Raw `agri_data` (1,300 images) contains 2–18 augmented clones per original photograph (crop ~3×, weed ~6–9×, up to 18×) and 34 verified label errors. Deduplicating to **281 unique field photographs** (`203 crop`, `78 weed`; `224 train / 57 test`) and applying 4-direction GLCM yields honest, leak-free performance:

| Model | Test Accuracy (57 imgs) | Wilson 95% CI | Macro-F1 | Train 5-Fold CV | Full 10×5 Repeated CV |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **Random Forest** | **94.74%** (54/57) | [85.6%, 98.2%] | **93.35%** | **93.31% ± 3.96%** | **95.13% ± 2.70%** |
| Gradient Boosting | 92.98% (53/57) | [83.3%, 97.2%] | 90.95% | 92.44% ± 4.12% | 93.17% ± 3.92% |
| Logistic Regression | 87.72% (50/57) | [76.8%, 93.9%] | 83.81% | 89.29% ± 2.56% | 88.54% ± 4.04% |
| SVM (RBF) | 84.21% (48/57) | [72.6%, 91.5%] | 81.45% | 80.38% ± 3.73% | 81.25% ± 3.95% |

Random Forest overfitting & calibration summary on `dataset_clean` (4-dir GLCM):
- **Test Accuracy:** 94.74% (54/57) — **100.00%** (51/51) on predictions above the 0.65 confidence threshold (`10.5%` abstained as `unknown`)
- **Full 10×5 Repeated CV:** 95.13% ± 2.70%
- **Train 5-Fold CV:** 93.31% ± 3.96%
- **Out-of-Bag (OOB) Estimate:** 93.75%
- **Training Set Accuracy:** 100.00%

Full 4-scenario ablation (isolating deduplication vs. 4-direction GLCM) is archived in [reports/leaky_vs_clean_comparison.md](reports/leaky_vs_clean_comparison.md).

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
