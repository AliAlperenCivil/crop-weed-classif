# FloraScan — Masked-Feature A/B Experiment (V0 vs V1 vs V2) *(FULL MODE — 10×5 CV, 200 perms)*

- **Dataset:** `dataset_clean` (`281` unique images: `224 train` / `57 test`; `203 crop`, `78 weed`)
- **V0 vs `cv_service` parity guard:** PASS (`max_abs_diff = 0.00e+00`)
- **D4 invariance guard:** V0/V1/V2 color+GLCM exact (`max diff <= 5.55e-17`), HOG rel diff `<= 0.55%`
- **Empty-mask fallback guard:** `PASS`

## 1. Internal Performance — 10×5 Repeated Stratified CV (All 281 Images) & 224/57 Holdout

| Variant | Model | 10×5 CV Acc | 10×5 Macro-F1 | Δ F1 vs V0 (p_NB) | CV Crop Rec | CV Weed Rec | Unk @0.65 | Conf Acc | Holdout (57) Acc / F1 |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **V0** | Random Forest | 95.13% ± 2.70% | **93.71%** | REF | 97.98% | 87.74% | 9.0% | 98.19% | 94.74% (54/57) / 93.35% |
| **V0** | Gradient Boosting | 93.17% ± 3.92% | **91.22%** | REF | 96.31% | 85.01% | 2.1% | 94.26% | 92.98% (53/57) / 90.95% |
| **V0** | Logistic Regression | 88.54% ± 4.04% | **85.31%** | REF | 93.19% | 76.40% | 7.6% | 91.76% | 87.72% (50/57) / 83.81% |
| **V0** | SVM (RBF) | 81.25% ± 3.95% | **77.51%** | REF | 84.24% | 73.52% | N/A | N/A | 84.21% (48/57) / 81.45% |
| **V1** | Random Forest | 95.38% ± 2.83% | **93.97%** | +0.27 (`p=0.904`) | 98.61% | 86.98% | 8.4% | 98.29% | 94.74% (54/57) / 93.06% |
| **V1** | Gradient Boosting | 94.56% ± 2.86% | **93.05%** | +1.83 (`p=0.467`) | 97.43% | 87.08% | 1.9% | 95.51% | 96.49% (55/57) / 95.48% |
| **V1** | Logistic Regression | 91.49% ± 3.09% | **88.89%** | +3.58 (`p=0.118`) | 96.44% | 78.55% | 5.8% | 93.40% | 91.23% (52/57) / 88.44% |
| **V1** | SVM (RBF) | 81.14% ± 3.88% | **77.37%** | -0.15 (`p=0.633`) | 84.24% | 73.13% | N/A | N/A | 84.21% (48/57) / 81.45% |
| **V2** | Random Forest | 95.70% ± 2.73% | **94.53%** | +0.82 (`p=0.695`) | 97.82% | 90.15% | 7.6% | 98.92% | 98.25% (56/57) / 97.78% |
| **V2** | Gradient Boosting | 94.95% ± 2.77% | **93.52%** | +2.30 (`p=0.401`) | 97.53% | 88.21% | 1.5% | 95.49% | 98.25% (56/57) / 97.78% |
| **V2** | Logistic Regression | 91.92% ± 2.84% | **89.37%** | +4.06 (`p=0.058`) | 97.03% | 78.60% | 4.1% | 93.21% | 91.23% (52/57) / 88.44% |
| **V2** | SVM (RBF) | 85.02% ± 3.77% | **82.34%** | +4.83 (`p=0.012`) | 85.71% | 83.22% | N/A | N/A | 85.96% (49/57) / 83.76% |

## 2. Soil-Hue Counterfactual Stress Test (RF on 57 Test Images, Green-Mask Protected)

| Variant | Scenario | Raw Acc (k/57) | Δ vs Base | Flip Rate | Mean Conf Δ | Clamped Soil % | Med \|Δgr\| |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | `baseline` | 94.74% (54/57) | +0 | **0.0%** (0) | +0.0000 | 0.00% | 0.00000 |
| **V0** | `hue_+12` | 91.23% (52/57) | -2 | **3.5%** (2) | +0.0368 | 22.93% | 0.00000 |
| **V0** | `hue_-12` | 96.49% (55/57) | +1 | **5.3%** (3) | +0.0135 | 0.34% | 0.00000 |
| **V0** | `hue_class_swap` | 85.96% (49/57) | -5 | **12.3%** (7) | +0.0625 | 53.82% | 0.00000 |
| **V1** | `baseline` | 94.74% (54/57) | +0 | **0.0%** (0) | +0.0000 | 0.00% | 0.00000 |
| **V1** | `hue_+12` | 94.74% (54/57) | +0 | **0.0%** (0) | +0.0007 | 22.93% | 0.00000 |
| **V1** | `hue_-12` | 94.74% (54/57) | +0 | **0.0%** (0) | -0.0004 | 0.34% | 0.00000 |
| **V1** | `hue_class_swap` | 94.74% (54/57) | +0 | **0.0%** (0) | +0.0009 | 53.82% | 0.00000 |
| **V2** | `baseline` | 98.25% (56/57) | +0 | **0.0%** (0) | +0.0000 | 0.00% | 0.00000 |
| **V2** | `hue_+12` | 96.49% (55/57) | -1 | **1.8%** (1) | +0.0012 | 22.93% | 0.00000 |
| **V2** | `hue_-12` | 96.49% (55/57) | -1 | **1.8%** (1) | +0.0011 | 0.34% | 0.00000 |
| **V2** | `hue_class_swap` | 96.49% (55/57) | -1 | **1.8%** (1) | +0.0019 | 53.82% | 0.00000 |

## 3. Shortcut-Learning Probes (All 281 Images)

### (a) Plant-Removed Probe (`b2`, 6 color/texture features)

| Variant | Balanced Acc | ROC-AUC | Permuted AUC | Permutation p-value | Note |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **V0** | 89.27% ± 4.72% | **0.9654** ± 0.0273 | 0.9668 | `0.0050` |  |
| **V1** | 83.02% ± 4.94% | **0.9026** ± 0.0446 | 0.9127 | `0.0050` |  |
| **V2** | 50.00% ± 0.00% | **0.5000** ± 0.0000 | 0.5000 | `1.0000` | Tautological by design (empty mask -> 0.0) |

### (b) Within-Class Soil-Hue Regression Probe (9 features → `soil_H_median`, 10×5 CV R²)

> Non-tautological leakage test: measures whether soil Hue can be predicted from the 9-element feature vector *within* each class independently (R² ≈ 0 means zero soil leakage).

| Variant | Crop (`n=203`) Soil-Hue CV R² | Weed (`n=78`) Soil-Hue CV R² | Max Within-Class R² |
| :--- | ---: | ---: | ---: |
| **V0** | `+0.7878` ± 0.0904 | `+0.6815` ± 0.1089 | **`+0.7878`** |
| **V1** | `+0.6589` ± 0.0978 | `+0.1408` ± 0.3387 | **`+0.6589`** |
| **V2** | `+0.6915` ± 0.1014 | `+0.1113` ± 0.3566 | **`+0.6915`** |

## 4. Fold-Internal Photometric Augmentation A/B (RF, K=4 in Train Folds Only)

| Variant | CV Acc | CV Macro-F1 | Δ F1 vs Unaug (p_NB) | CV Weed Rec | Δ WR vs Unaug (p_NB) | Unk @0.65 | Conf Acc |
| :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| **V1+aug** | 95.84% ± 2.99% | **94.71%** | +0.73 (`p=0.660`) | 90.72% | +3.74 (`p=0.366`) | 6.9% | 98.02% |
| **V2+aug** | 96.48% ± 2.24% | **95.53%** | +1.01 (`p=0.356`) | 92.18% | +2.02 (`p=0.427`) | 5.1% | 98.73% |

## 5. Partial Phase 2 Gate Check (K1, K2, K3 — Internal Criteria; K4 in External Report)

| Variant | K1 (Soil Swap Flip ≤5% & Within-Class R² ≤0.10 or <V0/2) | K2 (CV F1 ≥ V0−3.0 & ConfAcc ≥95%) | K3 (Holdout CropRec ≥90% & CV CropRec ≥ V0−3.0) | Internal Gate |
| :--- | :---: | :---: | :---: | :---: |
| **V1** | ❌ (swap_flip=0.0%, R2_c=+0.66, R2_w=+0.14) | ✅ (dF1=+0.27, ConfAcc=98.3%) | ✅ (HO_CR=100.0%, dCV_CR=+0.63) | **FAIL** |
| **V2** | ❌ (swap_flip=1.8%, R2_c=+0.69, R2_w=+0.11) | ✅ (dF1=+0.82, ConfAcc=98.9%) | ✅ (HO_CR=100.0%, dCV_CR=-0.16) | **FAIL** |
