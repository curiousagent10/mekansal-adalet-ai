# Mekânsal Adalet Analiz Motoru (`mekansal-adalet-ai`)

Kentsel alanlarda park, yeşil alan ve kamusal tesislerin mekânsal dağılımını değerlendiren; **GeoJSON dosyalarından belirtilen bölgenin uydu görüntülerini, nüfus yoğunluğunu, OpenStreetMap (OSM) verilerini ve 5 bantlı derin öğrenme segmentasyonuyla** birleştirerek en adil yeni tesis konumlarını öneren CBS & Yapay Zekâ karar destek uygulaması.

---

## Temel Özellikler

* **5 Bantlı Multispektral Derin Öğrenme (`MultispectralParcelNet`):** Sentinel-2 L2A (10m) görüntülerinin `B04, B03, B02, B08, B11` bantlarını işleyerek beyaz/metal sanayi çatıları ve beton yapılar ile gerçek açık/boş arsaları yüksek doğrulukla ayırır.
* **Anlık Spektral Zenginleştirme & İnce Kenar Dalı:** `UnetPlusPlus (ResNet34)` omurgasına paralel tam çözünürlüklü (`1x`) konvolüsyon dalı ve model içi anlık `NDVI`, `NDBI`, `NDWI` hesaplaması içerir.
* **Canlı Çok Kaynaklı Veri Hattı:**
  * **Sentinel-2 L2A & Landsat-8/9:** Microsoft Planetary Computer STAC API üzerinden bulutsuz uydu katmanları (`NDVI`, `NDBI`, `LST`, 5 bantlı `ms5`).
  * **WorldPop (100m):** Gerçek nüfus dağılımı ve 10 dakikalık yürüme erişimi analizi.
  * **OpenStreetMap (Overpass API):** Mevcut tesislerin otomatik çekimi ve korunan alanların (mevcut park, orman, mezarlık, spor sahası, su) mutlak kısıt olarak dışlanması.
* **Adil Dağılım vs. Rant Odaklı Karşılaştırma:** İnteraktif harita, yürüme süresi dağılım grafiği ve önerilen noktaların GeoJSON çıktısı.
* **Çift Görünüm Modu:** Vatandaş/karar verici için *Sade Görünüm* ve harita/CBS uzmanları için *Teknik Görünüm*.

---

## Model Eğitimi ve Performans

* **Eğitim Bölgeleri:** İstanbul Avrupa ve Anadolu yakasından 6 farklı kent/sanayi/konut dokusu (*Maslak–Kağıthane, Bağcılar–İkitelli, Sultangazi–Cebeci, Ümraniye–Ataşehir, Kartal–Pendik, Esenyurt–Avcılar*).
* **Ön İşleme:** Sentinel-2 PB 04.00+ `+1000` radyometrik ofset düzeltmesi, fiziksel yansıtma eşikleri ve 3×3 morfolojik temizlik (~900 m² altı dar sokak gürültüsünün filtrelenmesi).
* **Mimari:** `MultispectralParcelNet` (`UnetPlusPlus-ResNet34` + `Full-Res Edge Branch`, 5 → 8 kanal).
* **Doğrulama Skoru:** 40 epoch sonunda **Global Validation IoU: `0.8625`** (`models/best_unet_5band.pth`).

---

## Proje Yapısı

```text
mekansal-adalet-ai/
├── src/
│   ├── app.py                      # Streamlit web arayüzü ve harita görselleştirme
│   ├── build_real_seg_dataset.py   # 6 İstanbul bölgesi için 5 bantlı eğitim seti üretici
│   ├── train_seg.py                # MultispectralParcelNet (PyTorch) eğitim betiği
│   ├── infer_seg.py                # Kayan pencere (sliding-window) tahmin ve OSM dışlama maskesi
│   ├── sentinel_fetcher.py         # Planetary Computer Sentinel-2 & Landsat-8/9 veri çekici
│   ├── pop_fetcher.py              # WorldPop 100m nüfus katmanı ve ızgara eşleme
│   ├── osm_fetcher.py              # Overpass API mevcut tesis ve korunan yeşil alan çekici
│   ├── grid.py                     # UTM analiz ızgarası üretimi
│   ├── indices.py                  # Hibrit uydu/simülasyon özellik çıkarımı
│   └── scoring.py                  # Mekânsal adalet skorlaması ve Top-K yer seçimi
├── models/
│   └── best_unet_5band.pth         # Eğitilmiş 5 bantlı segmentasyon ağırlıkları
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Ortamı Hazırla
```bash
pip install -r requirements.txt
```

### 2. Uygulamayı Başlat
```bash
streamlit run src/app.py
```

### 3. (Opsiyonel) Veri Setini Yeniden Üret ve Modeli Eğit
```bash
python src/build_real_seg_dataset.py --stride 64
python src/train_seg.py --data-dir data/seg_ms --out-model models/best_unet_5band.pth --epochs 40 --batch-size 16
```

---

## Metodoloji Notu

Mevcut park, koru, orman, mezarlık ve spor sahaları uydu görüntüsünde yeşil/açık görünse de kentsel hizmet kanibalizasyonunu önlemek amacıyla OSM vektör katmanından rasterize edilerek AI olasılık haritasında kesin olarak `0.0` (yapılaşmaya/öneriye kapalı) şeklinde maskelenir. Böylece yalnızca tescilsiz ve atıl boş alanlar aday olarak değerlendirilir.
