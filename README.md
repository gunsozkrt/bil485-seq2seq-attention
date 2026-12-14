# BIL 485 Derin Öğrenme — Türkçe Sosyal Medya Yazım Normalizasyonu

> **İstanbul Medeniyet Üniversitesi — BIL 485 Derin Öğrenme Dönem Projesi (2026)**  
> **Ders Sorumlusu:** Dr. Öğr. Üyesi İshak DÖLEK  
> **Proje Başlığı:** Encoder–Decoder + Bahdanau Attention Mimarisiyle Türkçe Sosyal Medya Yazım Normalizasyonu  

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gunsozkrt/bil485-seq2seq-attention/blob/main/BIL485_Seq2Seq_Attention.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](#nasıl-çalıştırılır)
[![Gradio Demo](https://img.shields.io/badge/Canlı%20Demo-Gradio-0f766e.svg)](#nasıl-çalıştırılır)

---

## Grup Üyeleri ve Görev Dağılımı

| Üye | Ad Soyad & Öğrenci No | Sorumluluk Alanı |
| :--- | :--- | :--- |
| **1. Üye** | **Sümeyye Öztürk** — `24120205030` | 7 alanlı paralel veri setinin oluşturulması, Unicode NFC & Türkçe İ/ı ön işleme, sızıntısız Train/Val/Test (%80/%10/%10) bölme, EDA görselleştirmeleri, BLEU-4/chrF/CER/WER metrikleri, Vanilla Baseline kıyaslaması ve kategorize hata analizi |
| **2. Üye** | **Güneş Özkurt** — `24120205018` | Karakter sözlüğü, Vanilla Seq2Seq, UniGRU + Attention ve BiGRU + Bahdanau Attention mimarisi (PyTorch), eğitim boru hattı (Cross-Entropy, Adam, Teacher Forcing, Gradient Clipping), kayıp eğrileri, Attention ısı haritaları ve Gradio canlı demo arayüzü |
| **Ortak** | **Sümeyye Öztürk & Güneş Özkurt** | Kod inceleme, GitHub deposu düzeni, Proje Raporu (`BIL485_Proje_Raporu.md`) ve 10 slaytlık sunum (`BIL485_Sunum.pptx`) |

---

## Depo İçeriği

```text
bil485-seq2seq-attention/
├── BIL485_Seq2Seq_Attention.ipynb   # Tüm proje (veri, EDA, 3 model, eğitim, test, hata analizi + Gradio canlı demo)
├── BIL485_Proje_Raporu.md           # Ayrıntılı proje raporu
├── BIL485_Sunum.pptx                # 10 slaytlık dönem projesi sunumu
├── figures/                         # Rapor ve sunumdaki 7 yüksek çözünürlüklü grafik
└── README.md
```

---

## Elde Edilen Sonuçlar

### Sızıntısız Test Seti (805 Cümle)

| Model | Parametre | BLEU-4 ↑ | chrF ↑ | Kelime F1 ↑ | Tam Eşleşme ↑ | CER ↓ | WER ↓ | Hız (ms/cümle) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| İşlenmemiş Girdi (No-Op) | — | 25.85 | 66.72 | 48.07 | %4.22 | %14.46 | %52.10 | — |
| Vanilla Seq2Seq (Baseline) | 98.571 | 0.05 | 9.14 | 2.91 | %0.00 | %152.92 | %557.14 | 1.20 ms |
| UniGRU + Bahdanau Attention | 149.435 | 85.54 | 96.34 | 93.72 | %61.49 | %1.43 | %6.71 | 2.36 ms |
| **BiGRU + Bahdanau Attention ★** | **251.003** | **94.40** | **98.45** | **97.41** | **%82.86** | **%0.66** | **%2.70** | **2.81 ms** |

### Bağımsız Gerçekçi Sosyal Medya Dış Test Seti (70 Elle Derlenmiş Cümle)

| Model | BLEU-4 ↑ | chrF ↑ | Kelime F1 ↑ | Tam Eşleşme ↑ | CER ↓ | WER ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| İşlenmemiş Girdi (No-Op) | 6.91 | 48.48 | 24.24 | %2.86 | %24.57 | %76.21 |
| Vanilla Seq2Seq (Baseline) | 0.08 | 6.58 | 1.26 | %0.00 | %228.58 | %777.37 |
| UniGRU + Bahdanau Attention | 55.49 | 83.71 | 74.15 | %32.86 | %8.24 | %28.18 |
| **BiGRU + Bahdanau Attention ★** | **66.56** | **89.33** | **82.38** | **%41.43** | **%6.04** | **%19.17** |

### Örnek Çıktılar

| Gürültülü Girdi | BiGRU + Bahdanau Attention Çıktısı |
| :--- | :--- |
| `hcm odevin son teslim tarihi nezaman` | `Hocam, ödevin son teslim tarihi ne zaman?` |
| `bnce bu film harikaaa kesin izle` | `Bence bu film harika, kesinlikle izle.` |
| `bgn hava cok soguk disari cikmicam` | `Bugün hava çok soğuk, dışarı çıkmayacağım.` |
| `pcnin fani cok ses cikariyo yeniden baslaticam` | `Bilgisayarın fanı çok ses çıkarıyor, yeniden başlatacağım.` |
| `kadikoyde hava cok ruzgarli siki giyin` | `Kadıköy'de hava çok rüzgarlı, sıkı giyin.` |
| `Merhaba, yarın saat 3'te kütüphanede buluşalım.` | `Merhaba, yarın saat 3'te kütüphanede buluşalım.` *(Temiz koruma)* |

---

## Nasıl Çalıştırılır? (Google Colab — Tek Dosya)

1. Yukarıdaki **Open In Colab** rozetine tıklayın (veya `BIL485_Seq2Seq_Attention.ipynb` dosyasını [Google Colab](https://colab.research.google.com) üzerinde açın).
2. Üst menüden **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
3. **Çalışma Zamanı → Tümünü Çalıştır (Run All)** seçeneğine tıklayın.
4. Son hücre çalıştığında oluşan **Gradio canlı demo linki** üzerinden modeli anlık olarak test edebilirsiniz.
