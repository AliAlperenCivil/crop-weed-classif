# FloraScan — External Weed Generalization Benchmark (`CottonWeedID15`)

- **External set (read-only, zero training/tuning):** `300` images (`20` per species × 15 species, group-aware UUID deduplicated, `seed=42`, center-square → `512×512`)
- **Decision gates:** Pi logic (`min_green=0.03` → `empty`, `threshold=0.65` → `unknown`)
- **False-positive guard:** Every variant's `dataset_clean/test` (`41 crop`) Crop Recall is reported alongside external Weed Recall.

## 1. Overall External Performance — Random Forest Variants (+ FP Guard)

| Variant | Raw Weed Recall (k/N) | Confident Weed Rate | Unknown @0.65 | Empty (<0.03) | False Crop Rate | `dataset_clean/test` Crop Recall (FP Guard) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | **44.00%** (132/300) | 28.33% (85) | 32.3% (97) | 0.3% (1) | 39.0% (117) | **97.56%** |
| **V1** | **66.00%** (198/300) | 48.00% (144) | 29.3% (88) | 0.3% (1) | 22.3% (67) | **100.00%** |
| **V2** | **55.33%** (166/300) | 30.00% (90) | 39.0% (117) | 0.3% (1) | 30.7% (92) | **100.00%** |
| **V1+aug** | **62.00%** (186/300) | 49.67% (149) | 20.3% (61) | 0.3% (1) | 29.7% (89) | **100.00%** |
| **V2+aug** | **52.33%** (157/300) | 34.67% (104) | 26.0% (78) | 0.3% (1) | 39.0% (117) | **100.00%** |

## 2. All 4 Classifiers on CottonWeedID15 (Raw Weed Recall / `dataset_clean/test` Crop Recall)

| Variant | Random Forest | Gradient Boosting | Logistic Regression | SVM (RBF) |
| :--- | :---: | :---: | :---: | :---: |
| **V0** | 44.0% / 97.6% | 52.7% / 97.6% | 37.0% / 95.1% | 36.7% / 85.4% |
| **V1** | 66.0% / 100.0% | 59.3% / 100.0% | 53.0% / 97.6% | 37.7% / 85.4% |
| **V2** | 55.3% / 100.0% | 56.3% / 100.0% | 58.3% / 97.6% | 29.0% / 85.4% |

## 3. Exact McNemar Paired Tests (RF Raw Weed Recall)

| Comparison (A vs B) | A only right | B only right | Discordant | Exact p-value |
| :--- | ---: | ---: | ---: | ---: |
| `V2 vs V0` | 56 | 22 | 78 | **`0.0001`** |
| `V1 vs V0` | 75 | 9 | 84 | **`0.0000`** |
| `V2 vs V1` | 5 | 37 | 42 | **`0.0000`** |
| `V2+aug vs V2` | 10 | 19 | 29 | **`0.1360`** |

## 4. Performance by `green_ratio` Band (RF Raw Weed Recall)

| `green_ratio` Band | n | V0 | V1 | V2 | V1+aug | V2+aug |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <10% | 41 | 43.9% | 97.6% | 92.7% | 95.1% | 97.6% |
| 10-45% (working window) | 219 | 49.8% | 69.9% | 58.4% | 66.7% | 53.4% |
| >45% | 40 | 12.5% | 12.5% | 0.0% | 2.5% | 0.0% |

## 5. Per-Species Raw Weed Recall (15 Species, RF)

| Species | n | V0 | V1 | V2 | V1+aug | V2+aug |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carpetweeds | 20 | 40.0% | 100.0% | 100.0% | 100.0% | 95.0% |
| Crabgrass | 20 | 40.0% | 85.0% | 65.0% | 80.0% | 65.0% |
| Eclipta | 20 | 85.0% | 75.0% | 60.0% | 75.0% | 65.0% |
| Goosegrass | 20 | 30.0% | 80.0% | 65.0% | 85.0% | 65.0% |
| Morningglory | 20 | 40.0% | 65.0% | 50.0% | 60.0% | 45.0% |
| Nutsedge | 20 | 30.0% | 90.0% | 90.0% | 90.0% | 100.0% |
| PalmerAmaranth | 20 | 40.0% | 50.0% | 30.0% | 45.0% | 25.0% |
| Prickly Sida | 20 | 60.0% | 60.0% | 50.0% | 60.0% | 25.0% |
| Purslane | 20 | 55.0% | 50.0% | 55.0% | 45.0% | 50.0% |
| Ragweed | 20 | 5.0% | 15.0% | 5.0% | 15.0% | 0.0% |
| Sicklepod | 20 | 75.0% | 80.0% | 70.0% | 75.0% | 65.0% |
| SpottedSpurge | 20 | 90.0% | 100.0% | 100.0% | 100.0% | 90.0% |
| SpurredAnoda | 20 | 15.0% | 10.0% | 0.0% | 0.0% | 0.0% |
| Swinecress | 20 | 0.0% | 55.0% | 50.0% | 35.0% | 45.0% |
| Waterhemp | 20 | 55.0% | 75.0% | 40.0% | 65.0% | 50.0% |

## 6. Feature Distribution Shift Diagnostics (Medians: CottonWeedID15 vs `dataset_clean`)

| Feature | V0 `clean crop` | V0 `clean weed` | V0 `CottonWeed` | V2 `clean crop` | V2 `clean weed` | V2 `CottonWeed` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `h_mean` | 31.23 | 44.77 | 34.02 | 56.00 | 54.94 | 48.47 |
| `s_mean` | 56.99 | 37.03 | 70.12 | 91.04 | 77.18 | 102.37 |
| `v_mean` | 146.08 | 139.55 | 154.52 | 178.48 | 150.61 | 144.15 |
| `green_ratio` | 0.30 | 0.11 | 0.21 | 0.30 | 0.11 | 0.21 |
| `contour_count` | 5.00 | 44.50 | 20.00 | 5.00 | 44.50 | 20.00 |
| `area` | 4593.00 | 1400.00 | 3303.75 | 4593.00 | 1400.00 | 3303.75 |
| `contrast` | 891.34 | 1454.04 | 815.54 | 436.55 | 955.50 | 329.72 |
| `homogeneity` | 0.07 | 0.05 | 0.07 | 0.08 | 0.05 | 0.11 |
| `hog_mean` | 0.16 | 0.16 | 0.16 | 0.12 | 0.11 | 0.12 |

## 7. Combined Phase 2 Production Gate Verdict (K1 + K2 + K3 + K4 — Read-Only)

| Variant | K1 (Soil Independence) | K2 (Internal CV F1 & ConfAcc) | K3 (Crop Recall FP Guard) | K4 (External Weed ≥ V0) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V1** | ❌ | ✅ | ✅ | ✅ (66.0% vs V0 44.0%, p=0.000) | **FAIL** |
| **V2** | ❌ | ✅ | ✅ | ✅ (55.3% vs V0 44.0%, p=0.000) | **FAIL** |

**Phase 2 Automatic Recommendation:** `KEEP_V0_REPORT_FINDINGS` *(diagnostic only; awaiting user approval)*.
