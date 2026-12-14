Konu: Proje Konusu Güncellemesi ve Çalışma Planı – Kentsel Alanlarda Kış Koşullarına Bağlı Yol ve Kaldırım Risklerinin Derin Öğrenme Tabanlı Görüntü Analizi ile Tespiti

Sayın Hocam,

Görüntü İşleme dersi kapsamındaki dönem projem için belirlediğimiz "Kentsel Alanlarında Kış Koşullarına Bağlı Yol ve Kaldırım Risklerinin Derin Öğrenme Tabanlı Görüntü Analizi ile Tespiti" konusu doğrultusunda çalışma planımı ve yöntemimi aşağıda bilgilerinize sunarım.

1. Projenin Amacı ve Kapsamı
Erzurum gibi kış koşullarının yoğun yaşandığı kentlerde yaya ve araç güvenliğini tehdit eden yüzey risklerinin (buzlanma, sulu kar, yoğun kar birikimi vb.) otomatik olarak tespit edilmesi amaçlanmaktadır. Bu kapsamda kentsel yol ve kaldırım görüntüleri analiz edilerek yüzey durumları dört temel risk seviyesinde sınıflandırılacaktır:

Düşük Risk: Kuru / temiz zemin

Orta Risk: Islak / erimiş karlı zemin

Yüksek Risk: Kar kaplı zemin

Kritik Risk: Buzlu / gizli buzlanmalı (black ice) ve kaygan sulu karlı zemin

2. Veri Seti ve Ön İşleme Stratejisi
Veri Seti: Kış koşullarında kentsel yol ve kaldırım yüzeylerini içeren açık erişimli kamuya açık görüntü veri setleri (ViSnow ve kış yol yüzeyi sınıflandırma veri kümeleri) birleştirilerek dengeli ve etiketli bir kıyaslama (benchmark) veri seti oluşturulacaktır. Veri sızıntısını (data leakage) önlemek amacıyla veri seti sahne/görüntü gruplarına göre %70 Eğitim, %15 Doğrulama ve %15 Test olarak ayrılacaktır.

Görüntü İşleme Teknikleri: Kış görüntülerinde sık karşılaşılan kar parlaması ve düşük kontrast sorunlarını gidermek için CIELAB renk uzayında CLAHE (Kontrast Sınırlı Adaptif Histogram Eşitleme) aydınlatma normalizasyonu uygulanacak ve ham görüntülerle karşılaştırmalı ablasyon (ablation) deneyleri yapılacaktır. Ayrıca gökyüzü ve binalar gibi arka plan gürültülerini elemek için yol/kaldırım bölgesine odaklanan İlgi Bölgesi (ROI) kırpma/maskeleme yaklaşımı kullanılacaktır.

3. Yöntem ve Model Karşılaştırması
Görüntü işleme ve derin öğrenme yaklaşımlarının başarım farkını ortaya koymak için iki aşamalı bir deney düzeneği kurulacaktır:

Klasik Görüntü İşleme Taban Modeli (Baseline): GLCM doku öznitelikleri ve HSV/LAB renk histogramları çıkarılarak Destek Vektör Makineleri (SVM) ile referans bir sınıflandırma modeli oluşturulacaktır.

Derin Öğrenme Mimarileri: Aynı veri bölünmesi ve hiperparametre koşulları altında ResNet-50, ConvNeXt-Tiny ve Swin-Tiny mimarileri eğitilerek performansları karşılaştırılacaktır.

4. Değerlendirme Metrikleri ve Çıktılar
Modeller yalnızca genel doğruluk (Accuracy) ile değil, özellikle kritik buzlanma sınıfındaki başarıyı ölçen kapsamlı metriklerle değerlendirilecektir:

Sınıflandırma Metrikleri: Genel Doğruluk, Macro-F1, Weighted-F1, sınıf bazlı Kesinlik (Precision), Duyarlılık (Recall) ve ROC-AUC değerleri.

Hata ve Açıklanabilirlik Analizi: Normalleştirilmiş Karmaşıklık Matrisleri (Confusion Matrix) ve modelin karar verirken gerçekten yol/kaldırım yüzeyine odaklandığını doğrulayan Grad-CAM ısı haritaları.

Hesaplama Verimliliği: Gerçek zamanlı kentsel izleme sistemlerine uygunluğu göstermek amacıyla görüntü başına çıkarım süresi (ms) ve FPS değerleri.

Tüm deneyler Google Colab (NVIDIA T4 GPU) ortamında tekrarlanabilir (reproducible) şekilde gerçekleştirilecek olup, elde edilen bulgular kapsamlı bir teknik rapor ve kaynak kod deposu halinde teslim edilecektir.

Saygılarımla,

M. Javid Miakhil

Yazılım Mühendisliği Yüksek Lisans Öğrencisi

Atatürk Üniversitesi