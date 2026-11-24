# FloraScan — Leaky (`dataset_final`) vs Clean (`dataset_clean`) Model Comparison

Four scenarios isolate the effect of deduplication + label cleaning vs. 4-direction GLCM averaging:
- **S0:** `dataset_final` + 1-dir GLCM *(legacy leaky baseline — 93.8% clone leakage & 34 label errors, including 8 in test)*
- **S1:** `dataset_final` + 4-dir GLCM *(GLCM effect only on leaky split)*
- **S2:** `dataset_clean` + 1-dir GLCM *(deduplication + label cleanup only)*
- **S3:** `dataset_clean` + 4-dir GLCM *(production candidate)*

> **Methodological note:** S0 and S1 test accuracies are evaluated against `dataset_final/test`, which contains 8 verified mislabeled images and 93.8% near-duplicate leakage from `train`. S2 and S3 are evaluated on zero-leakage, label-cleaned unique photographs.

## Summary Table (All 4 Models)

| Scenario | Dataset (Train/Test) | GLCM | Model | Test Acc | Wilson 95% CI | Macro-F1 | Train 5-Fold CV | Full 10×5 CV | Unknown @0.65 |
| :--- | :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **S0** | `dataset_final` (1041/259) | 1-dir | Random Forest | **96.91%** (251/259) | [94.0%, 98.4%] | 96.91% | 96.64% ± 0.80% | — | 0.8% |
| **S0** | `dataset_final` (1041/259) | 1-dir | SVM (RBF) | **86.49%** (224/259) | [81.8%, 90.1%] | 86.47% | 83.48% ± 2.67% | — | N/A |
| **S0** | `dataset_final` (1041/259) | 1-dir | Logistic Regression | **88.42%** (229/259) | [83.9%, 91.8%] | 88.42% | 86.46% ± 2.80% | — | 16.2% |
| **S0** | `dataset_final` (1041/259) | 1-dir | Gradient Boosting | **94.98%** (246/259) | [91.6%, 97.0%] | 94.98% | 96.16% ± 0.67% | — | 0.8% |
| **S1** | `dataset_final` (1041/259) | 4-dir | Random Forest | **96.91%** (251/259) | [94.0%, 98.4%] | 96.91% | 96.54% ± 0.82% | — | 0.4% |
| **S1** | `dataset_final` (1041/259) | 4-dir | SVM (RBF) | **85.33%** (221/259) | [80.5%, 89.1%] | 85.30% | 83.38% ± 3.35% | — | N/A |
| **S1** | `dataset_final` (1041/259) | 4-dir | Logistic Regression | **89.19%** (231/259) | [84.8%, 92.4%] | 89.19% | 86.36% ± 2.46% | — | 14.7% |
| **S1** | `dataset_final` (1041/259) | 4-dir | Gradient Boosting | **96.91%** (251/259) | [94.0%, 98.4%] | 96.91% | 96.06% ± 1.02% | — | 2.7% |
| **S2** | `dataset_clean` (224/57) | 1-dir | Random Forest | **94.74%** (54/57) | [85.6%, 98.2%] | 93.06% | 93.31% ± 3.96% | 94.91% ± 3.08% | 10.5% |
| **S2** | `dataset_clean` (224/57) | 1-dir | SVM (RBF) | **84.21%** (48/57) | [72.6%, 91.5%] | 81.45% | 80.83% ± 3.22% | 81.21% ± 4.00% | N/A |
| **S2** | `dataset_clean` (224/57) | 1-dir | Logistic Regression | **87.72%** (50/57) | [76.8%, 93.9%] | 83.81% | 91.08% ± 2.79% | 89.11% ± 3.86% | 7.0% |
| **S2** | `dataset_clean` (224/57) | 1-dir | Gradient Boosting | **89.47%** (51/57) | [78.9%, 95.1%] | 85.80% | 92.43% ± 3.60% | 93.49% ± 3.49% | 3.5% |
| **S3** | `dataset_clean` (224/57) | 4-dir | Random Forest | **94.74%** (54/57) | [85.6%, 98.2%] | 93.35% | 93.31% ± 3.96% | 95.13% ± 2.70% | 10.5% |
| **S3** | `dataset_clean` (224/57) | 4-dir | SVM (RBF) | **84.21%** (48/57) | [72.6%, 91.5%] | 81.45% | 80.38% ± 3.73% | 81.25% ± 3.95% | N/A |
| **S3** | `dataset_clean` (224/57) | 4-dir | Logistic Regression | **87.72%** (50/57) | [76.8%, 93.9%] | 83.81% | 89.29% ± 2.56% | 88.54% ± 4.04% | 7.0% |
| **S3** | `dataset_clean` (224/57) | 4-dir | Gradient Boosting | **92.98%** (53/57) | [83.3%, 97.2%] | 90.95% | 92.44% ± 4.12% | 93.17% ± 3.92% | 1.8% |

## Random Forest Overfitting & Calibration Check

| Scenario | Train Acc | OOB Acc | 5-Fold CV | Test Acc | Full 10×5 CV | Unknown @0.65 | Acc on Confident |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S0** (`dataset_final`, 1-dir) | 99.81% | 97.21% | 96.64% | **96.91%** | — | 0.8% | 96.89% |
| **S1** (`dataset_final`, 4-dir) | 99.71% | 97.02% | 96.54% | **96.91%** | — | 0.4% | 96.90% |
| **S2** (`dataset_clean`, 1-dir) | 100.00% | 94.64% | 93.31% | **94.74%** | 94.91% ± 3.08% | 10.5% | 100.00% |
| **S3** (`dataset_clean`, 4-dir) | 100.00% | 93.75% | 93.31% | **94.74%** | 95.13% ± 2.70% | 10.5% | 100.00% |
