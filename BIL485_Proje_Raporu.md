# BIL 485 — Derin Öğrenme Dönem Projesi Raporu

**Proje Başlığı:** Encoder–Decoder + Bahdanau Attention Mimarisiyle Türkçe Sosyal Medya Yazım Normalizasyonu  
**Ders / Kurum:** BIL 485 Derin Öğrenme — İstanbul Medeniyet Üniversitesi  
**Ders Sorumlusu:** Dr. Öğr. Üyesi İshak DÖLEK  

### Grup Üyeleri ve Görev Dağılımı (2 Kişilik Ekip)

| Üye | Ad Soyad & Öğrenci No | Sorumluluk Alanı |
| :--- | :--- | :--- |
| **1. Üye** | **Sümeyye Öztürk** — `24120205030` | 7 alanlı paralel veri setinin oluşturulması, Unicode NFC & Türkçe İ/ı ön işleme, sızıntısız Train/Val/Test (%80/%10/%10) bölme, EDA görselleştirmeleri, BLEU-4/chrF/CER/WER metrikleri, Vanilla Baseline kıyaslaması ve kategorize hata analizi |
| **2. Üye** | **Güneş Özkurt** — `24120205018` | Karakter sözlüğü, Vanilla Seq2Seq, UniGRU + Attention ve BiGRU + Bahdanau Attention mimarisi, eğitim boru hattı (Cross-Entropy, Adam, Teacher Forcing, Gradient Clipping), kayıp eğrileri, Attention ısı haritaları ve Gradio canlı demo arayüzü |
| **Ortak** | **Sümeyye Öztürk & Güneş Özkurt** | Kod inceleme, GitHub deposu düzeni, Proje Raporu (`BIL485_Proje_Raporu.md`) ve 10 slaytlık sunum hazırlığı (`BIL485_Sunum.pptx`) |

---

## 1. Özet

Sosyal medya platformları, anlık mesajlaşma uygulamaları ve çevrimiçi yorumlarda kullanılan Türkçe metinler; diyakritik düşürme (`ç/ğ/ı/ö/ş/ü -> c/g/i/o/s/u`), SMS/sohbet kısaltmaları (`slm`, `hcm`, `bnce`, `grsrz`), konuşma dili ek daralmaları (`geliyon`, `calisiyom`, `olcak`), karakter uzatmaları (`harikaaa`, `cokkk`), bitişik/ayrı yazım kusurları (`nezaman`, `varmı`) ve noktalama/büyük harf eksiklikleri içermektedir. Bu gürültü katmanı, standart Türkçe üzerinde eğitilmiş Doğal Dil İşleme (NLP) sistemlerinin başarımını ciddi biçimde düşürmektedir.

Bu projede, değişken uzunluklu girdi-çıktı eşlemesi gerektiren Türkçe sosyal medya yazım normalizasyonu problemi için **karakter tabanlı Çift Yönlü GRU (BiGRU) Encoder–Decoder + Bahdanau (Toplamsal) Attention** mimarisi uçtan uca geliştirilmiştir. Sistem, **9.342** sızıntısız ana paralel çift (7 farklı günlük alan, 8 gürültü olgusu) ve üreteçten tamamen bağımsız elle derlenmiş **70** gerçekçi sosyal medya cümlesi üzerinde üç kontrollü modelle karşılaştırılmıştır:
1. **Vanilla Seq2Seq (Attention'sız Baseline)** (`98.571` parametre)
2. **UniGRU + Bahdanau Attention (Ablasyon Modeli)** (`149.435` parametre)
3. **BiGRU + Bahdanau Attention (Önerilen Model)** (`251.003` parametre)

Deneysel sonuçlar, sabit bağlam vektörü $h_T$ kullanan Vanilla Seq2Seq modelinin uzun karakter dizilerinde ciddi bilgi darboğazı ve `<EOS>` üretimi çöküşüne uğradığını (`Test CER: %152,92`, `BLEU: 0,05`), Bahdanau Attention eklenmesiyle (`UniGRU + Attention`) hata oranının **100 katın üzerinde** azaldığını (`Test CER: %1,43`, `BLEU: 85,54`, `chrF: 96,34`) ve çift yönlü kodlayıcı (`BiGRU + Bahdanau Attention`) ile hata oranının yarıya daha inerek **Test Setinde 94,40 BLEU, 98,45 chrF, %97,41 Kelime F1, %82,86 Tam Eşleşme ve %0,66 CER** değerlerine ulaştığını kanıtlamıştır. Üreteçten tamamen bağımsız **70 cümlelik Gerçekçi Sosyal Medya Dış Test Setinde** ise önerilen model işlenmemiş girdinin **%24,57** olan CER değerini **%6,04**'e düşürmüş (`chrF: 89,33`), temiz Türkçe girdilerde **%0,00** yanlış müdahale (false-positive) oranı sağlamış ve cümle başına **~2,8 ms** gecikmeyle çalışmıştır.

---

## 2. Problem Tanımı ve Literatür İncelemesi

### 2.1 Problemin Önemi ve Yapısı
Türkçe sosyal medya normalizasyonu, gürültülü bir karakter dizisini $x = (x_1, \dots, x_{T_{\text{src}}})$ standart Türkçe karşılığı olan $y = (y_1, \dots, y_{T_{\text{tgt}}})$ dizisine dönüştüren koşullu dizi üretim problemidir:

$$P(y \mid x) = \prod_{t=1}^{T_{\text{tgt}}} P(y_t \mid y_1, \dots, y_{t-1}, x)$$

Veri analizimiz cümlelerin **%89,1**'inde girdi ve çıktı karakter uzunluğunun farklı olduğunu ortaya koymuştur (ör. `"hcm"` $\rightarrow$ `"Hocam,"` [+3 kar.], `"harikaaa"` $\rightarrow$ `"harika,"` [-1 kar.], `"kesin"` $\rightarrow$ `"kesinlikle"` [+5 kar.]). Bu durum sabit uzunluklu sınıflandırma (MLP/CNN) veya birebir karakter etiketleme yaklaşımlarını yetersiz kılar ve değişken uzunluklu **Encoder–Decoder** yapısını bilimsel olarak zorunlu kılar.

### 2.2 Literatürde Uygulanan Yaklaşımlar
1. **Kural Tabanlı ve Morfolojik Yaklaşımlar** (*Torunoğlu & Eryiğit, 2014; Eryiğit & Torunoğlu-Selamet, 2017*): Düzenli ifadeler, sözlükler ve sonlu durum dönüştürücüleri (FST) deterministik ve hızlıdır; ancak yeni kısaltmalara ve bağlama dayalı belirsizliklere (ör. `cok` $\rightarrow$ `çok`, `siki` $\rightarrow$ `sıkı`) karşı kırılgandır.
2. **İstatistiksel Makine Çevirisi (SMT)** (*Koehn, 2010*): Karakter/kelime hizalama tabloları ve n-gram dil modelleri kullanır; Türkçe'nin sondan eklemeli yapısında veri seyrekliği ve uzun mesafeli bağlam kaybı yaşar.
3. **Vanilla Encoder–Decoder (Attention'sız Seq2Seq)** (*Cho et al., 2014; Sutskever et al., 2014*): Değişken uzunluklu dönüşümü uçtan uca öğrenir; ancak tüm kaynak cümleyi tek bir sabit boyutlu vektöre ($h_T$) sıkıştırdığından bilgi darboğazına (information bottleneck) girer.
4. **Encoder–Decoder + Dikkat Mekanizması (Bahdanau / Luong Attention)** (*Bahdanau et al., 2015; Luong et al., 2015*): Çözücünün her adımda kodlayıcının tüm zaman adımlarına dinamik olarak odaklanmasını sağlar; uzun cümlelerde darboğazı çözer ve yorumlanabilir yumuşak hizalama ($\alpha_{jt}$) üretir.
5. **Transformer ve Büyük Dil Modelleri (LLM)** (*Vaswani et al., 2017*): Öz-dikkat (Self-Attention) ile yüksek genel başarı sunar; ancak küçük/orta ölçekli özel görevlerde yüksek bellek, gecikme, API bağımlılığı ve karbon/enerji maliyeti yaratır.

### 2.3 Mimari Seçim Gerekçesi
Bu projede **Karakter Tabanlı BiGRU + Bahdanau Attention** mimarisinin seçilme gerekçeleri dört bilimsel temele dayanır:
- **Sondan Eklemeli Dil & OOV Çözümü:** Türkçe'de kelime bazlı sözlükler hızla büyür (`3.022` kaynak kelimesine rağmen bağımsız gerçekçi testte **%5,74 Word-OOV**). Karakter tabanlı **75 tokenlık** sözlüğümüz bağımsız dış testte **%0,00 Char-OOV** sağlamıştır.
- **Bilgi Darboğazının Giderilmesi:** Sabit $h_T$ yerine her üretim adımında dinamik bağlam vektörü $c_t$ hesaplanır.
- **Çift Yönlü Bağlam (BiGRU vs. UniGRU):** Türkçe diyakritik (`o/ö`, `u/ü`, `s/ş`, `c/ç`) ve soru eki noktalama kararları yalnızca sol değil sağ komşu harflere de bağlıdır.
- **Parametre Verimliliği & Yorumlanabilirlik:** GRU hücresi LSTM'e benzer kapılı bellek mekanizmasını daha az parametreyle sunar; yalnızca **251.003** parametre (~1 MB disk boyutu) ile milisaniye düzeyinde çalışır ve canlı $\alpha_{jt}$ ısı haritasıyla şeffaf karar açıklaması sunar.

---

## 3. Veri Seti, Ön İşleme ve Keşifsel Veri Analizi (EDA)

### 3.1 Veri Seti Yapısı ve Sızıntısız Bölme
Veri seti `BIL485_Seq2Seq_Attention.ipynb` defteri içinde sabit rastgele tohum (`SEED = 42`) kullanılarak tekrar üretilebilir biçimde 7 günlük Türkçe alanda oluşturulmuştur: *Günlük Sohbet, Üniversite/Ders, Sosyal Medya, Alışveriş/Kargo, Teknoloji/Yazılım, Ulaşım/Şehir, Kültür/Spor*.

Veri sızıntısını (data leakage) sıfırlamak için üç katmanlı protokol uygulanmıştır:
1. Benzersiz temiz Türkçe hedef cümleler alana göre tabakalı (stratified) olarak **gürültü üretilmeden önce** `%80 Eğitim / %10 Doğrulama / %10 Test` şeklinde bölünmüştür.
2. Çoklu gürültü varyantı artırımı yalnızca eğitim bölmesi içinde uygulanmış; tüm bölmeler ve bağımsız dış test seti arasında hem hedef hem kaynak düzeyinde kesişimin **0** olduğu `assert` kontrolleriyle doğrulanmıştır.
3. Karakter sözlüğü (`CharVocab`) yalnızca eğitim (`train`) verisi üzerinden kurulmuştur.

| Bölme | Paralel Çift | Benzersiz Hedef | Rol |
| :--- | :---: | :---: | :--- |
| **Eğitim (`train`)** | 7.739 | 6.391 | Model parametre ve sözlük öğrenimi |
| **Doğrulama (`val`)** | 798 | 798 | Hiperparametre seçimi, LR düşürme, en iyi ağırlık seçimi |
| **Test (`test`)** | 805 | 805 | Sızıntısız kapalı alan nicel değerlendirme |
| **Toplam Ana Veri** | **9.342** | **7.994** | 7 alan, 8 sosyal medya gürültü olgusu |
| **Gerçekçi Dış Test (`realistic_eval`)** | **70** | **70** | Üreteçten tamamen bağımsız elle derlenmiş genelleme testi |

### 3.2 Ön İşleme ve EDA Bulguları
- **Unicode & Türkçe Büyük-Küçük Harf Ön İşleme:** Python'un varsayılan `.lower()` davranışının `'İ'` karakterini birleşik nokta (`U+0307`) ile bozmasını engellemek amacıyla NFC normalizasyonu ve Türkçe'ye duyarlı `tr_lower` / `tr_upper` dönüşümleri uygulanmıştır.
- **Uzunluk İstatistikleri:** Kaynak ortalama **57,17 ± 14,92** karakter (`min=15, max=99`), hedef ortalama **60,09 ± 14,76** karakter (`min=20, max=100`); ortalama genişleme **+2,92 karakter** ve uzunluk değişim oranı **%89,1**'dir.
- **Sözlük ve OOV Kıyaslaması:** Eğitim karakter sözlüğü **71 benzersiz karakter + 4 özel token = 75 token** (`<PAD>, <SOS>, <EOS>, <UNK>`). Bağımsız gerçekçi testte **Char-OOV = %0,00**, buna karşın kelime bazlı **Word-OOV = %5,74** ölçülmüştür.

![EDA Genel Bakış](figures/eda_overview.png)

---

## 4. Önerilen Mimari ve Eğitim Yöntemi

### 4.1 Matematiksel Formülasyon
1. **Karakter Gömme:** Her girdi karakteri $x_j$ öğrenilen yoğun vektör uzayına eşlenir: $e(x_j) \in \mathbb{R}^{48}$, ardından Dropout ($p=0.15$) uygulanır.
2. **Çift Yönlü GRU Kodlayıcı:** İleri ($\overrightarrow{h}_j \in \mathbb{R}^{96}$) ve geri ($\overleftarrow{h}_j \in \mathbb{R}^{96}$) gizli durumlar birleştirilerek her konum için $h_j = [\overrightarrow{h}_j ; \overleftarrow{h}_j] \in \mathbb{R}^{192}$ üretilir. Çözücü başlangıç durumu:
   $$s_0 = \tanh\!\left(W_{\text{init}}[\overrightarrow{h}_T ; \overleftarrow{h}_1] + b_{\text{init}}\right) \in \mathbb{R}^{96}$$
3. **Bahdanau Toplamsal Dikkat:**
   $$e_{jt} = V_{\text{attn}}^\top \tanh\!\left(U_{\text{attn}} h_j + W_{\text{attn}} s_{t-1}\right)$$
   $$\alpha_{jt} = \frac{\exp(e_{jt})}{\sum_{k=1}^{T_{\text{src}}} \exp(e_{kt})} \quad (\text{PAD konumları } -\infty \text{ ile maskelenir})$$
   $$c_t = \sum_{j=1}^{T_{\text{src}}} \alpha_{jt} h_j \in \mathbb{R}^{192}$$
4. **GRU Çözücü ve Çıkış Katmanı:**
   $$s_t = \text{GRU}\!\left(s_{t-1},\; [e(\hat{y}_{t-1}) ; c_t]\right), \qquad \ell_t = \text{softmax}\!\left(V_{\text{out}} [s_t ; c_t ; e(\hat{y}_{t-1})] + b_{\text{out}}\right)$$
5. **Kayıp Fonksiyonu:** Dolgu (`<PAD>`) konumları dışlanarak çok sınıflı çapraz entropi (Cross-Entropy) minimize edilir:
   $$\mathcal{L}(\theta) = -\sum_{t=1}^{T_{\text{tgt}}} \log P(y_t \mid y_1^{t-1}, x; \theta)$$

![Mimari Diyagram](figures/architecture_diagram.png)

### 4.2 Hiperparametreler ve Eğitim Kararlılığı
Tüm modeller aynı veri bölmeleri ve aynı hiperparametre protokolüyle eğitilmiştir:

| Parametre | Değer | Gerekçe |
| :--- | :--- | :--- |
| Embedding / GRU Gizli / Dikkat Boyutu | `48 / 96 / 64` | Hafif, genelleme gücü yüksek, düşük aşırı öğrenme |
| Dropout / Ağırlık Azaltımı | `0.15` / `1e-5` | Düzenlileştirme (regularization) |
| Optimizasyon & Öğrenme Hızı | `Adam (lr=4e-3)` + `ReduceLROnPlateau (×0.5)` | Adaptif adım boyu ve platoda ince yakınsama |
| **Gradient Clipping** | `max_norm = 1.0` | **Pascanu et al., 2013:** BPTT'de patlayan gradyan koruması |
| **Teacher Forcing** | `0.90 -> 0.35` doğrusal azalım | Hızlı başlangıç + çıkarım uyumsuzluğu (*exposure bias*) azaltımı |
| Mini-Batch & Örnekleme | `Batch = 128`, Uzunluk Kovalı (`BucketBatchSampler`) | Dolgulama israfını azaltma ve eğitim verimliliği |
| Epoch & En İyi Model Seçimi | `12 Epoch`, `ValLoss (TF=0.0)` tabanlı kayıt | Doğrulama setinde serbest üretim başarımına göre en iyi checkpoint |

![Eğitim ve Doğrulama Eğrileri](figures/loss_curves.png)

---

## 5. Deneysel Sonuçlar ve Hata Analizi

### 5.1 Nicel Performans Karşılaştırması

#### A. Sızıntısız Test Seti (805 Cümle)

| Model | Parametre | BLEU-4 | chrF | Kelime F1 | Tam Eşleşme | CER ↓ | WER ↓ | Hız (ms/cümle) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| İşlenmemiş Girdi (No-Op) | — | 25.85 | 66.72 | 48.07 | %4.22 | %14.46 | %52.10 | — |
| Vanilla Seq2Seq (Baseline) | 98.571 | 0.05 | 9.14 | 2.91 | %0.00 | %152.92 | %557.14 | 1.20 ms |
| UniGRU + Bahdanau Attention | 149.435 | 85.54 | 96.34 | 93.72 | %61.49 | %1.43 | %6.71 | 2.36 ms |
| **BiGRU + Bahdanau Attention ★** | **251.003** | **94.40** | **98.45** | **97.41** | **%82.86** | **%0.66** | **%2.70** | **2.81 ms** |

#### B. Bağımsız Gerçekçi Sosyal Medya Dış Test Seti (70 Elle Derlenmiş Cümle)

| Model | BLEU-4 | chrF | Kelime F1 | Tam Eşleşme | CER ↓ | WER ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| İşlenmemiş Girdi (No-Op) | 6.91 | 48.48 | 24.24 | %2.86 | %24.57 | %76.21 |
| Vanilla Seq2Seq (Baseline) | 0.08 | 6.58 | 1.26 | %0.00 | %228.58 | %777.37 |
| UniGRU + Bahdanau Attention | 55.49 | 83.71 | 74.15 | %32.86 | %8.24 | %28.18 |
| **BiGRU + Bahdanau Attention ★** | **66.56** | **89.33** | **82.38** | **%41.43** | **%6.04** | **%19.17** |

![Model Karşılaştırması](figures/model_comparison.png)

### 5.2 Cümle Uzunluğu ve Bilgi Darboğazı Analizi
Test seti dört uzunluk dilimine (`<=40`, `41–55`, `56–70`, `>70` karakter) bölünerek incelenmiştir:
- **Vanilla Seq2Seq (Darboğaz):** Tüm uzunluk dilimlerinde `chrF` 10,4'ten 7,4'e düşmüş; sabit 96 boyutlu $h_T$ vektörü cümle sonunu ve `<EOS>` zamanlamasını kaybettiği için çözücü tekrar döngüsüne girerek (`"a a a a..."`) yüksek CER (%108–%261) üretmiştir.
- **BiGRU + Bahdanau Attention:** Kısa cümlelerde `chrF = 96.07` (`CER = %1.71`), çok uzun (>70 kar.) cümlelerde dahi **`chrF = 98.91` (`CER = %0.40`)** elde ederek uzunluk arttıkça bozulma yaşamadığını ve bilgi darboğazının tamamen aşıldığını göstermiştir.

![Uzunluk Darboğazı Analizi](figures/length_degradation.png)

### 5.3 Yumuşak Hizalama (Bahdanau Dikkat Isı Haritaları)
Aşağıdaki karakter düzeyli dikkat ağırlığı ($\alpha_{jt}$) ısı haritaları, modelin standart Türkçe üretirken her adımda doğru kaynak karakterlerine odaklandığını göstermektedir:
- Sol panel (`"hcm odevin son teslim tarihi nezaman"` $\rightarrow$ `"Hocam, ödevin son teslim tarihi ne zaman?"`): `"hcm"` kısaltmasının `"Hocam,"` biçimine yumuşak genişlemesi, `"o"` harfinin sağ bağlamla `"ö"`ye dönüşmesi ve `"nezaman"` bitişik yazımının `"ne zaman?"` olarak ayrılması keskin köşegen hizalamayla gözlemlenmektedir.
- Sağ panel (`"bnce bu film harikaaa kesin izle"` $\rightarrow$ `"Bence bu film harika, kesinlikle izle."`): `"harikaaa"`daki uzatılmış `'a'` karakterlerinin tek `'a'` harfine daraldığı, `"kesin"` kelimesinin `"kesinlikle"`ye genişlediği açıkça görülmektedir.

![Bahdanau Dikkat Isı Haritaları](figures/attention_heatmaps.png)

### 5.4 Kategorize Hata Analizi ve Olgu Bazlı Başarım
Test setindeki (805 cümle) tüm tahminler dilsel hata kategorilerine ayrılmıştır:
- **Çift Yönlü Kodlayıcının Somut Katkısı (BiGRU vs. UniGRU):**
  - Diyakritik (`ç/ğ/ı/ö/ş/ü`) hataları **57 cümleden 3 cümleye** (%94,7 azalma) düşmüştür.
  - Noktalama ve büyük-küçük harf hataları **109 cümleden 25 cümleye** (%77,1 azalma) inmiştir.
  - Kısaltma ve ek çözümleme hataları **44 cümleden 11 cümleye** (%75,0 azalma) gerilemiştir.
  - Kelime atlama / tekrar / kuyruk bozulması hataları Vanilla'daki **805** cümleden BiGRU'da yalnızca **2** cümleye inmiştir.
- **Gürültü Olgusu Bazında CER İyileşmesi (İşlenmemiş $\rightarrow$ BiGRU+Attention):**
  - *Bitişik/Ayrı Yazım:* `%18,3 -> %0,8` | *Karakter Uzatma:* `%18,1 -> %0,5` | *Diyakritik Düşürme:* `%17,3 -> %0,7`
  - *Ek Daralması:* `%17,3 -> %0,8` | *Kısaltma:* `%16,8 -> %0,8` | *Yazım/Klavye Hatası:* `%16,6 -> %1,8` (en zorlayıcı olgu)
  - *Temiz Metin Koruma (False-Positive):* **`%0,00 CER`** — standart Türkçe cümlelere gereksiz müdahale yapılmamaktadır.
- **Bağımsız Dış Sette Gözlemlenen Gerçek Hata Örnekleri:** Eğitim verisinde hiç geçmeyen veya farklı cümle pozisyonunda beliren çok yoğun sessiz kısaltmalar (`"kib"` cümle sonunda, `"ltfn ... cvp"`, `"slm nbr ... geliyon mu"`) modelin en sık zorlandığı durumlardır. Bu analiz, gerçek sosyal medya verisiyle alan uyarlaması ve Beam Search çözümlemesinin gelecek çalışma olarak yüksek potansiyel taşıdığını göstermektedir.

![Kategorize Hata Analizi](figures/error_analysis.png)

---

## 6. Canlı Demo Uygulaması ve Tekrar Üretilebilirlik

Tüm veri oluşturma, EDA, model eğitimi, nicel değerlendirme, hata analizi ve canlı demo adımları harici hiçbir Python dosyasına ihtiyaç duymadan tek dosya halindeki **`BIL485_Seq2Seq_Attention.ipynb`** defterinde toplanmıştır. Defterin son hücresindeki **Gradio Canlı Demo** arayüzü Google Colab (T4 GPU) veya yerel Jupyter ortamında çalıştırıldığında paylaşılabilir bir web bağlantısı üretir; kullanıcıdan alınan herhangi bir gürültülü Türkçe cümle için üç modelin çıktılarını yan yana gösterir ve **Bahdanau Dikkat Ağırlığı Isı Haritasını ($\alpha_{jt}$)** anlık olarak çizer.

Projenin çalıştırma adımları depo kökündeki `README.md` dosyasında yer almaktadır.

---

## 7. Kaynakça

1. Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015.
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP 2014.
3. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS 2014.
4. Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP 2015.
5. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). *On the Difficulty of Training Recurrent Neural Networks*. ICML 2013.
6. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017.
7. Eryiğit, G., & Torunoğlu-Selamet, D. (2017). *Social Media Text Normalization for Turkish*. Natural Language Engineering, 23(6), 835–875.
8. Popović, M. (2015). *chrF: character n-gram F-score for automatic MT evaluation*. WMT 2015.
