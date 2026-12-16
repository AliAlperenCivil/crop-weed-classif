# Aşama 0 — Dış Veri Setleri Salt-Okunur Yapısal Denetim Raporu

> **Protokol:** Sıfır model eğitimi, sıfır test erişimi, `_candidate_datasets/` üzerinde salt-okunur denetim (`seed=42`).

## 1. Veri Seti Geneli Özeti

| Veri Seti | Görüntü | Toplam Kutu | Ekin / Ot Kutu | Kare Başına Kutu (Ort / Med / P90) | Karışık Kare (`crop+weed`) | Genel Örtüşme (`IoU≥0.10`) | Ekin–Ot Örtüşme (`IoU≥0.10`) | `<20px` @640 | Tahmini Pi 4B Süre (Ort GT) |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **ACRE** | 1000 | 56530 | 5995 (10.6%) / 50535 (89.4%) | 56.53 / 46.0 / 113.1 | 989 (98.9%) | 17.99% | 2.33% | 68.7% | **4855.4 ms** |
| **Mendeley** | 1120 | 17693 | 14019 (79.23%) / 3674 (20.77%) | 15.8 / 14.0 / 28.0 | 1087 (97.05%) | 9.22% | 0.0% | 11.86% | **1356.8 ms** |

## 2. Ekin Alt Kümesi Bazında Yapısal Karşılaştırma

| Veri Seti / Alt Küme | Görsel | Kutu (Ort/Med/P90) | Karışık Kare | Genel Örtüşme `≥0.10` | Ekin–Ot `>0` / `≥0.10` | `<20px` @640 | Etiketsiz Yeşil* | Maske Dışı GT | Toprak Ring AUC | Tahmini Pi (ms) | Durum |
| :--- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `ACRE/Bean` | 500 | 70.56/62.0/126.1 | 491 (98.2%) | 18.32% | 20.62% / 3.25% | 65.74% | 0.0% | 33.59% | 0.532 | 6060.2 | **ELENİR** |
| `ACRE/Maize` | 500 | 42.5/28.0/92.1 | 498 (99.6%) | 17.45% | 24.73% / 0.81% | 73.62% | 1.09% | 29.63% | 0.515 | 3650.5 | **ELENİR** |
| `Mendeley/Black bean` | 140 | 17.53/16.0/30.0 | 130 (92.86%) | 12.27% | 1.3% / 0.0% | 8.88% | 9.36% | 0.0% | 0.567 | 1505.5 | **ELENİR** |
| `Mendeley/Canola` | 140 | 16.0/13.0/26.0 | 129 (92.14%) | 6.12% | 4.2% / 0.0% | 7.86% | 16.73% | 0.0% | 0.544 | 1374.2 | **RİSKLİ** |
| `Mendeley/Corn` | 140 | 13.53/12.0/24.0 | 140 (100.0%) | 20.17% | 4.01% / 0.0% | 2.01% | 7.76% | 0.0% | 0.558 | 1162.0 | **RİSKLİ** |
| `Mendeley/Field pea` | 140 | 12.91/11.0/21.0 | 140 (100.0%) | 9.68% | 1.11% / 0.0% | 2.99% | 5.19% | 0.0% | 0.561 | 1109.2 | **RİSKLİ** |
| `Mendeley/Flax` | 140 | 15.71/14.0/24.0 | 136 (97.14%) | 5.27% | 0.64% / 0.0% | 22.32% | 12.07% | 1.08% | 0.535 | 1349.7 | **RİSKLİ** |
| `Mendeley/Lentil` | 140 | 15.46/15.0/21.1 | 137 (97.86%) | 3.1% | 0.74% / 0.0% | 16.31% | 27.02% | 0.0% | 0.521 | 1327.6 | **RİSKLİ** |
| `Mendeley/Soybean` | 140 | 23.98/18.5/44.1 | 139 (99.29%) | 9.95% | 1.22% / 0.0% | 20.23% | 11.67% | 0.0% | 0.520 | 2059.5 | **ELENİR** |
| `Mendeley/Sugar beet` | 140 | 11.26/9.0/19.0 | 136 (97.14%) | 7.55% | 1.59% / 0.0% | 5.71% | 19.43% | 0.38% | 0.555 | 966.9 | **UYGUN** |

*Not (`Etiketsiz Yeşil`): `n=25` örneklemde ham `HSV (35–85)` bağlı bileşenlerinin (`alan ≥ %0.1`) hiçbir GT kutusuyla `IoU ≥ 0.05` kesişmeyen yüzdesidir; etiketlenmemiş bitki, gölge/kenar parçası veya kopuk yaprak içerebilir — `stage0_visual_samples/` mozaikleriyle gözle doğrulanmalıdır.*

## 3. Ardışık Kare / Oturum Yapısı ve Sızıntı Riski

| Alt Küme | Oturum / Klasör | Ardışık Benzerlik (Med / P90 / `>0.50`) | Zaman Aralığı Medyan (sn) | Oturum Sayısı (`Δt>30s` / `>120s`) |
| :--- | ---: | :---: | ---: | :---: |
| `ACRE/Bean` | 5 | 0.569 / 0.638 / 80.0% | — | 5 batch |
| `ACRE/Maize` | 5 | 0.644 / 0.743 / 86.7% | — | 5 batch |
| `Mendeley/Black bean` | 1 | 0.203 / 0.66 / 16.7% | 4.07 | 29 / 21 |
| `Mendeley/Canola` | 1 | 0.179 / 0.767 / 18.3% | 3.01 | 34 / 24 |
| `Mendeley/Corn` | 1 | 0.181 / 0.84 / 20.0% | 4.07 | 37 / 27 |
| `Mendeley/Field pea` | 1 | 0.283 / 0.49 / 10.0% | 2.27 | 32 / 20 |
| `Mendeley/Flax` | 1 | 0.293 / 0.523 / 15.0% | 3.23 | 23 / 16 |
| `Mendeley/Lentil` | 1 | 0.252 / 0.424 / 1.7% | 1.58 | 32 / 19 |
| `Mendeley/Soybean` | 1 | 0.252 / 0.575 / 11.7% | 2.71 | 29 / 18 |
| `Mendeley/Sugar beet` | 1 | 0.101 / 0.476 / 10.0% | 3.67 | 26 / 16 |

- **ACRE `split_dictionary.json` denetimi:** `{'train': {'n_images': 700, 'n_batches': 10}, 'test_final': {'n_images': 200, 'n_batches': 10}, 'test_dev': {'n_images': 100, 'n_batches': 10}}` (10 ardışık çekim oturumunun tamamı üç bölmeye de karışmaktadır — kullanılmamalıdır).

## 4. Alt Küme Bazında Tespit Edilen Risk Bayrakları

- **`ACRE/Bean` (`ELENİR`):** Pi 4B hız bütçesi aşımı (6060.2 ms > 1000 ms); çok küçük kutu yoğunluğu @640px (65.74% <20px); yeşil maske dışı GT (33.59%)
- **`ACRE/Maize` (`ELENİR`):** Pi 4B hız bütçesi aşımı (3650.5 ms > 1000 ms); çok küçük kutu yoğunluğu @640px (73.62% <20px); yeşil maske dışı GT (29.63%)
- **`Mendeley/Black bean` (`ELENİR`):** Pi 4B hız bütçesi aşımı (1505.5 ms > 1000 ms)
- **`Mendeley/Canola` (`RİSKLİ`):** Pi 4B hız bütçesi aşımı (1374.2 ms > 1000 ms)
- **`Mendeley/Corn` (`RİSKLİ`):** Pi 4B hız bütçesi aşımı (1162.0 ms > 1000 ms)
- **`Mendeley/Field pea` (`RİSKLİ`):** Pi 4B hız bütçesi aşımı (1109.2 ms > 1000 ms)
- **`Mendeley/Flax` (`RİSKLİ`):** Pi 4B hız bütçesi aşımı (1349.7 ms > 1000 ms)
- **`Mendeley/Lentil` (`RİSKLİ`):** Pi 4B hız bütçesi aşımı (1327.6 ms > 1000 ms)
- **`Mendeley/Soybean` (`ELENİR`):** Pi 4B hız bütçesi aşımı (2059.5 ms > 1000 ms)
- **`Mendeley/Sugar beet` (`OTOMATİK: UYGUN → GÖRSEL DENETİM SONRASI: KARIŞTIRICI/ELENİR`):** Sayısal metrikler temiz görünse de aşağıdaki görsel denetimde kritik deney düzeneği karıştırıcısı (siyah plastik saksı/viyol + beyaz etiket çubuğu) ve etiketsiz doğal otlar tespit edildi.

## 5. Görsel Adli Denetim Bulguları (`stage0_visual_samples/`)

Sayısal tablonun tek başına yakalayamadığı iki kritik gerçek, `stage0_visual_samples/*.jpg` mozaiklerinin doğrudan görsel incelenmesiyle doğrulanmıştır:

1. **Mendeley NDSU (`Weed-crop RGB dataset`) — Yapay Saksı/Viyol Karıştırıcısı (*Shortcut Confounder*):**
   - Sayısal tabloda tüm `17.693` kutuda `crop–weed IoU ≥ 0.10` örtüşmesinin **`%0.0`** çıkmasının nedeni doğal tarla ayrıklığı değildir: `field_164756*`, `field_164757*`, `field_1660*` ve `field_cas22*` çekimlerinin tamamında yabani otların (`kırmızı kutu`) büyük çoğunluğu **siyah kare plastik saksı/viyol içinde (çoğunlukla beyaz plastik isim etiketiyle)** ekim sıralarının arasındaki boş toprak koridoruna yerleştirilmiştir; ekinler (`yeşil kutu`) ise doğrudan toprakta büyümektedir.
   - `V1` (GLCM + HOG tüm kırpılmış kutudan hesaplanır) bu veriyle eğitilirse yabani ot yaprağını değil **siyah kare plastik saksı kenarını / beyaz etiketi** ezberleyerek yapay yüksek skor (`shortcut learning`) üretecektir.
   - Ek olarak `Sugar beet` ve `Corn` dış çekimlerinde saksı dışındaki doğal küçük yabani otların bir kısmı etiketsiz bırakılmıştır (`Etiketsiz Yeşil %19.43`); `Field pea`, `Flax`, `Lentil`, `Canola` ve `Soybean` alt kümelerinde ise iki ekin sırası yapışık yeşil duvar oluşturmaktadır.
2. **ACRE (`The_ACRE_Crop-Weed_Dataset`) — Gerçek Tarla ve Eksiksiz Etiket, Ama Klasik ML İçin Fiziksel Sınır Aşımı:**
   - ACRE tamamen gerçek tarla çekimidir; plastik saksı karıştırıcısı yoktur ve etiket bütünlüğü olağanüstü yüksektir (`Etiketsiz Yeşil %0.0–1.09`, 12 kontrol panelinin 11'inde `UnmG: 0`).
   - Ancak kare başına **`42.5–70.6` bitki** (`P90: 92–126`), `640 px` robot ölçeğinde **`%65.7–73.6` oranında `< 20×20 px` mikro-fide**, **`%29.6–33.6` yeşil maske dışı GT** ve büyük mısır/fasulye yapraklarının doğrudan altında/içinde büyüyen otlar (`%20.6–24.7` temas) nedeniyle klasik HSV/bağlı-bileşen + Pi 4B `V1` (`3.65–6.06 sn/kare`) boru hattının fiziksel sınırını açıkça aşmaktadır.

## 6. Aşama 0 Checkpoint Karar Özeti

- **ACRE:** Gerçekçi ve eksiksiz etiketli; ancak klasik ML için **Aşama 0'da `ELENİR`** (yalnızca Faz 2 derin öğrenme / YOLO veya instance segmentation kıyaslaması için uygundur).
- **Mendeley NDSU:** Sayısal metriklerde `Sugar beet` ilk bakışta uygun görünse de görsel denetimde **siyah plastik saksı + beyaz etiket karıştırıcısı** tespit edildiği için gerçek tarla çoklu-bitki kanıtı olarak **bilimsel açıdan geçersizdir (`ELENİR / RİSKLİ`)**.
- **Önerilen Karar:** İki dış veri setinde de Aşama 1–2'ye geçmek yerine **Aşama 0'da dürüst `NO-GO` kapanışı** yapmak (veya kullanıcı yine de kontrollü bir teşhis isterse: ya saksısız/ayrık gerçek tarla verisi olarak kendi robot kameramızla çekilecek Aşama 3 saha setini beklemek, ya da Mendeley `Sugar beet`'te yalnızca saksı-kestirmesi kanıtı/kırpım teşhisi çalıştırmak).
