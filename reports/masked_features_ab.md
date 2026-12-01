# FloraScan — Masked-Feature A/B Experiment (V0 vs V1 vs V2) *(FULL MODE — 10×5 CV, 200 perms)*

- **Dataset:** `dataset_clean` (`281` unique images: `224 train` / `57 test`; `203 crop`, `78 weed`)
- **V0 vs `cv_service` parity guard:** PASS (`max_abs_diff = 0.00e+00`)
- **D4 invariance guard:** V0/V1/V2 color+GLCM exact (`max diff <= 5.55e-17`), HOG rel diff `<= 0.55%`
- **Empty-mask fallback guard:** `PASS`

## 1. Internal Performance — 10×5 Repeated Stratified CV (Train Only, n = 224) & 224/57 Holdout

| Variant | Model | 10×5 CV Acc | 10×5 Macro-F1 | Δ F1 vs V0 (p_NB) | CV Crop Rec | CV Weed Rec | Unk @0.65 | Conf Acc | Holdout (57) Acc / F1 |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **V0** | Random Forest | 94.37% ± 3.11% | **92.77%** | REF | 96.98% | 87.56% | 10.3% | 97.92% | 94.74% (54/57) / 93.35% |
| **V0** | Gradient Boosting | 93.44% ± 3.59% | **91.51%** | REF | 96.42% | 85.62% | 2.1% | 94.31% | 92.98% (53/57) / 90.95% |
| **V0** | Logistic Regression | 88.44% ± 3.56% | **85.02%** | REF | 93.47% | 75.31% | 7.3% | 91.43% | 87.72% (50/57) / 83.81% |
| **V0** | SVM (RBF) | 80.50% ± 6.24% | **76.37%** | REF | 84.59% | 69.90% | N/A | N/A | 84.21% (48/57) / 81.45% |
| **V1** | Random Forest | 94.38% ± 3.13% | **92.73%** | -0.05 (`p=0.986`) | 97.54% | 86.24% | 10.2% | 97.85% | 94.74% (54/57) / 93.06% |
| **V1** | Gradient Boosting | 93.75% ± 2.96% | **91.99%** | +0.48 (`p=0.869`) | 96.79% | 85.95% | 1.7% | 94.21% | 96.49% (55/57) / 95.48% |
| **V1** | Logistic Regression | 91.21% ± 3.63% | **88.61%** | +3.59 (`p=0.099`) | 95.89% | 79.06% | 5.9% | 93.63% | 91.23% (52/57) / 88.44% |
| **V1** | SVM (RBF) | 80.36% ± 6.10% | **76.13%** | -0.24 (`p=0.702`) | 84.65% | 69.26% | N/A | N/A | 84.21% (48/57) / 81.45% |
| **V2** | Random Forest | 94.73% ± 2.55% | **93.35%** | +0.58 (`p=0.837`) | 96.74% | 89.59% | 7.8% | 97.98% | 98.25% (56/57) / 97.78% |
| **V2** | Gradient Boosting | 94.06% ± 2.88% | **92.46%** | +0.95 (`p=0.771`) | 96.67% | 87.44% | 1.5% | 94.56% | 98.25% (56/57) / 97.78% |
| **V2** | Logistic Regression | 91.69% ± 3.69% | **89.15%** | +4.13 (`p=0.107`) | 96.50% | 79.23% | 4.5% | 93.09% | 91.23% (52/57) / 88.44% |
| **V2** | SVM (RBF) | 84.74% ± 5.59% | **81.79%** | +5.42 (`p=0.014`) | 86.44% | 80.27% | N/A | N/A | 85.96% (49/57) / 83.76% |

### 1b. Confidence Threshold Risk–Coverage Sweep (V1 RF, Train-Only 10×5 Out-of-Fold, n = 224 / 2,240 preds)

| Threshold | Unknown Rate | Confident Acc | Crop FP Rate (Sprayed) | Confident Weed Recall | Confident / Total |
| :---: | ---: | ---: | ---: | ---: | :---: |
| `0.50` | 0.0% | 94.38% | 2.47% (40) | 86.1% | 2240/2240 |
| `0.55` | 3.2% | 95.57% | 2.10% (34) | 82.9% | 2168/2240 |
| `0.60` | 7.1% | 96.93% | 1.36% (22) | 78.4% | 2082/2240 |
| **`0.65`** | **10.2%** | **97.81%** | **0.99% (16)** | **74.0%** | 2011/2240 |
| `0.70` | 13.5% | 98.61% | 0.56% (9) | 68.7% | 1937/2240 |
| `0.75` | 17.9% | 99.08% | 0.31% (5) | 61.0% | 1838/2240 |
| `0.80` | 22.9% | 99.13% | 0.31% (5) | 52.6% | 1727/2240 |
| `0.85` | 28.2% | 99.44% | 0.06% (1) | 44.8% | 1609/2240 |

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
| **V1+aug** | 94.78% ± 2.83% | **93.45%** | +0.72 (`p=0.739`) | 89.47% | +3.23 (`p=0.464`) | 8.7% | 97.82% |
| **V2+aug** | 96.25% ± 2.50% | **95.33%** | +1.98 (`p=0.221`) | 94.09% | +4.50 (`p=0.220`) | 6.3% | 98.10% |

## 5. Partial Phase 2 Gate Check (K1, K2, K3 — Internal Criteria; K4 in External Report)

| Variant | K1 (Soil Swap Flip ≤5% & Within-Class R² ≤0.10 or <V0/2) | K2 (CV F1 ≥ V0−3.0 & ConfAcc ≥95%) | K3 (Holdout CropRec ≥90% & CV CropRec ≥ V0−3.0) | Internal Gate |
| :--- | :---: | :---: | :---: | :---: |
| **V1** | ❌ (swap_flip=0.0%, R2_c=+0.66, R2_w=+0.14) | ✅ (dF1=-0.05, ConfAcc=97.9%) | ✅ (HO_CR=100.0%, dCV_CR=+0.56) | **FAIL** |
| **V2** | ❌ (swap_flip=1.8%, R2_c=+0.69, R2_w=+0.11) | ✅ (dF1=+0.58, ConfAcc=98.0%) | ✅ (HO_CR=100.0%, dCV_CR=-0.24) | **FAIL** |
