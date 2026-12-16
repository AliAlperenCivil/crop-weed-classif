# Aşama 2 — CropAndWeed (`Sugar beet` Temiz Alt Küme) Klasik ML Multi-ROI Raporu (`NO-GO`)

> **Protokol:** Yalnızca `train` bölmesi (`236` görsel, `38` oturum), 5-katlı oturum-gruplu CV (`GroupKFold`), `V1` paritesi doğrulandı (`max_abs_diff=0.00e+00`).

## 1. Ön-Kayıtlı `Go / No-Go` Kapı Sonuçları (`K1–K5`)

| Kapı | Eşik | Ölçülen (`train` Grup-CV) | Sonuç |
| :--- | :---: | :---: | :---: |
| `K1` Önerici Yakalama (`Recall @ IoU≥0.30`) | `≥ %75.0` | **`%65.03`** (karışık: `%54.98`) | **FAIL** |
| `K2` Eşleşmeyen Kutu Oranı (`max_IoU<0.10`) | `≤ %40.0` | **`%9.38`** | **PASS** |
| `K3` Kırpılmış ROI `Macro-F1` (`matched_prop|pad=0.20|cw=none`) | `≥ %85.0` | **`%65.31`** | **FAIL** |
| `K4` Ekin Koruma (`CropFP @ 0.65`) | `≤ %2.0` | **`%1.53`** (`13/852`) | **PASS** |
| `K5` Tahmini Pi 4B Kare Süresi (`mean N_ROI=5.38`) | `≤ 1000 ms` | **`497.4 ms`** (tahmini) | **PASS** |

- **Genel Karar:** **`NO-GO`**
- **`0.65` Eşiği Detayı (`matched_prop|pad=0.20|cw=none`):** Güvenli Doğruluk `%87.42`, Güvenli Ot Duyarlılığı `%16.30`, Belirsiz (`unknown`) `%11.78` (`122` ROI = `70` ekin + `52` ot).

## 2. Önerici 12-Varyant Izgara Özeti (`train`, `1280 px`)

| Varyant | `K1` Recall | Karışık Recall | `K2` Eşleşmeyen | Bölünme | Ort `N_ROI` (P90) | PC (ms) | Tahmini Pi (ms) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `hsv|light|minA=0.0003` | %59.20 | %51.58 | %13.75 | 1.32 | 6.1 (13.0) | 2.43 | 533.8 |
| `hsv|light|minA=0.0006` | %50.28 | %41.62 | %8.26 | 1.28 | 4.72 (11.0) | 2.33 | 414.7 |
| `hsv|light|minA=0.0012` | %41.56 | %29.89 | %5.28 | 1.22 | 3.61 (9.0) | 2.22 | 319.3 |
| `hsv|medium|minA=0.0003` | %61.83 | %54.87 | %10.73 | 1.21 | 5.65 (11.5) | 2.97 | 497.0 |
| `hsv|medium|minA=0.0006` | %52.17 | %45.13 | %5.74 | 1.19 | 4.43 (10.0) | 3.14 | 392.9 |
| `hsv|medium|minA=0.0012` | %42.18 | %32.24 | %4.33 | 1.15 | 3.42 (9.0) | 3.12 | 306.5 |
| `exg_otsu|light|minA=0.0003` | %62.34 | %51.70 | %12.94 | 1.25 | 6.03 (13.0) | 9.28 | 554.6 |
| `exg_otsu|light|minA=0.0006` | %51.16 | %40.09 | %7.48 | 1.21 | 4.53 (10.5) | 8.25 | 422.1 |
| `exg_otsu|light|minA=0.0012` | %41.56 | %27.20 | %5.23 | 1.15 | 3.4 (10.0) | 8.4 | 325.8 |
| `exg_otsu|medium|minA=0.0003` **(seçilen)** | %65.03 | %54.98 | %9.38 | 1.11 | 5.38 (11.0) | 8.9 | 497.4 |
| `exg_otsu|medium|minA=0.0006` | %53.61 | %43.61 | %5.14 | 1.10 | 4.21 (9.0) | 9.01 | 397.4 |
| `exg_otsu|medium|minA=0.0012` | %44.13 | %31.54 | %3.94 | 1.07 | 3.33 (9.0) | 8.75 | 321.1 |

## 3. ROI Sınıflandırma (`V1` + RF, 5-Katlı Oturum-Gruplu CV)

| Mod & Ayar | ROI (`C/W`) | Acc | `Macro-F1` | `Crop Rec` | `Weed Rec` | `CropFP @0.65` | `ConfAcc` | `Unk` (`C / W`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `oracle_gt|pad=0.20|cw=none` | 1593 (`1121/472`) | %79.35 | %73.93 | %88.76 | %56.99 | %4.28 | %84.86 | %20.4 (`192/133`) |
| `matched_prop|pad=0.20|cw=none` | 1036 (`852/184`) | %83.98 | %65.31 | %95.66 | %29.89 | %1.53 | %87.42 | %11.8 (`70/52`) |
| `oracle_gt|pad=0.20|cw=balanced` | 1593 (`1121/472`) | %78.28 | %73.10 | %86.80 | %58.05 | %5.98 | %84.25 | %21.1 (`193/143`) |
| `matched_prop|pad=0.20|cw=balanced` | 1036 (`852/184`) | %83.01 | %65.51 | %93.78 | %33.15 | %3.29 | %85.62 | %11.4 (`70/48`) |
| `oracle_gt|pad=0.40|cw=none` | 1593 (`1121/472`) | %77.84 | %71.99 | %87.78 | %54.24 | %4.46 | %84.19 | %23.4 (`205/167`) |
| `matched_prop|pad=0.40|cw=none` | 1036 (`852/184`) | %84.36 | %67.33 | %95.19 | %34.24 | %2.11 | %87.57 | %10.7 (`63/48`) |
| `oracle_gt|pad=0.40|cw=balanced` | 1593 (`1121/472`) | %76.90 | %71.03 | %86.62 | %53.81 | %6.69 | %83.39 | %23.3 (`202/169`) |
| `matched_prop|pad=0.40|cw=balanced` | 1036 (`852/184`) | %83.69 | %66.79 | %94.25 | %34.78 | %3.17 | %86.50 | %9.2 (`57/38`) |
