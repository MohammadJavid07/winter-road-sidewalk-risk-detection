# winter-road-sidewalk-risk-detection
# Kentsel Alanlarda Kış Koşullarına Bağlı Yol ve Kaldırım Risklerinin Derin Öğrenme Tabanlı Görüntü Analizi ile Tespiti
*(Deep Learning-Based Image Analysis for Detecting Winter-Related Road and Sidewalk Hazards in Urban Areas)*

Bu depo, kentsel yol ve kaldırım yüzeylerindeki kış kaynaklı kayma, donma ve kar birikimi risklerini **4 risk sınıfı** altında sınıflandıran, grup tabanlı veri sızıntısı önlenmiş (`GroupShuffleSplit`) ve **Grad-CAM** ile açıklanabilirliği doğrulanmış uçtan uca görüntü işleme ve derin öğrenme hattını içerir.

---

## Proje Özeti ve Risk Sınıfları

Sistem, yol ve kaldırım yüzey görüntülerini aşağıdaki dört risk seviyesine ayırır:

| Sınıf ID | Etiket | Risk Seviyesi | Görsel ve Fiziksel Yüzey Özellikleri |
| :---: | :--- | :--- | :--- |
| **0** | `0_Dusuk_Risk_Kuru_Temiz` | Düşük Risk | Kuru ve temiz asfalt/kaldırım yüzeyi, belirgin şerit çizgisi |
| **1** | `1_Orta_Risk_Islak_Erimis` | Orta Risk | Islak yüzey yansıması, erimiş kar ve yatay su/çamur izleri |
| **2** | `2_Yuksek_Risk_Kar_Kapli` | Yüksek Risk | Yüksek parlaklığa sahip tanecikli kar örtüsü |
| **3** | `3_Kritik_Risk_Buz_Sulu_Kar` | Kritik Risk | Mavimsi-gri buz tabakası, donmuş/sulu kar karışımı ve yüzey kırıkları |

---

## Depo Yapısı

```text
winter-road-sidewalk-risk-detection/
├── src/
│   ├── run_fast_colab.py            # Day 1: Sıfır-Drive hızlı önbellek (600 örnek) ve sızıntısız veri yükleyici
│   ├── day2_classical_baseline.py   # Day 2: GLCM doku + HSV/CIELAB renk öznitelikleri + RBF-SVM temel modeli
│   ├── day3_train_dl.py             # Day 3: ResNet18 derin öğrenme modeli eğitimi ve değerlendirmesi
│   └── day4_evaluate_gradcam.py     # Day 4: Son evrişim katmanı (layer4[-1]) üzerinden Grad-CAM görselleştirme
├── outputs/
│   ├── day1_metadata/               # Hızlı doğrulama kümesi manifestosu (fast_manifest.csv)
│   ├── day2_classical_baseline/     # Klasik model metrikleri (day2_metrics.json) ve karmaşıklık matrisi
│   ├── day3_dl_baseline/            # Derin öğrenme metrikleri (day3_metrics.json) ve karmaşıklık matrisi
│   └── day4_gradcam/                # 4 sınıflı Grad-CAM ızgarası, sınıf ısı haritaları ve güven skorları
└── README.md