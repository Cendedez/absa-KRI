# Aspect-Based Sentiment Analysis (ABSA) pada Opini Publik terhadap Kejaksaan Republik Indonesia

## Deskripsi Proyek

Penelitian ini bertujuan untuk menganalisis sentimen publik terhadap **Kejaksaan Republik Indonesia (KRI)** menggunakan pendekatan **Aspect-Based Sentiment Analysis (ABSA)**. Berbeda dengan analisis sentimen tradisional yang hanya mengklasifikasikan sentimen secara keseluruhan (positif/negatif/netral), ABSA mampu mengidentifikasi aspek-aspek spesifik yang dibicarakan publik dan sentimen yang melekat pada masing-masing aspek tersebut.

### Contoh ABSA

| Kalimat | Aspek | Sentimen |
|---------|-------|----------|
| "Penanganan kasus korupsi oleh Kejaksaan sangat lambat" | Penanganan Kasus | Negatif |
| "Transparansi informasi di website Kejaksaan sudah baik" | Transparansi | Positif |
| "Jaksa Agung tegas dalam memberantas mafia hukum" | Kepemimpinan | Positif |

---

## Tujuan Penelitian

1. Mengidentifikasi aspek-aspek utama yang dibicarakan publik terkait Kejaksaan RI
2. Mengklasifikasikan sentimen (positif, negatif, netral) pada setiap aspek
3. Membangun model ABSA berbasis deep learning/transformer untuk domain hukum Indonesia
4. Memberikan insight tentang persepsi publik terhadap kinerja Kejaksaan RI

---

## Sumber Data (2 Platform Utama)

Berdasarkan riset dan ketersediaan data, dipilih **2 sumber data utama** yang paling relevan:

### 1. Twitter/X

| Aspek | Detail |
|-------|--------|
| **Alasan Dipilih** | Volume tinggi, real-time, banyak opini spontan masyarakat tentang isu hukum |
| **Karakteristik Data** | Teks pendek (max 280 karakter), informal, banyak slang & singkatan |
| **Metode Scraping** | `Selenium` + `snscrape` (library Python untuk scraping Twitter tanpa API resmi) |
| **Platform** | Google Colab |
| **Volume Target** | 3.000 - 5.000 tweet |
| **Keyword** | `kejaksaan`, `kejagung`, `jaksa agung`, `jaksa`, `penuntutan`, `tuntutan jaksa` |
| **Periode Data** | 6 bulan terakhir (Nov 2025 - Mei 2026) |

**Kelebihan Twitter/X:**
- Opini publik yang spontan dan tidak terfilter
- Representasi berbagai lapisan masyarakat
- Data timestamped (bisa analisis tren temporal)
- Banyak digunakan dalam penelitian sentimen Indonesia (proven)

**Catatan Scraping di Colab:**
```python
# Pendekatan: Selenium + Chrome Headless di Google Colab
# Karena API Twitter/X berbayar, gunakan web scraping
# Library alternatif: ntscraper (Nitter scraper)
```

---

### 2. YouTube Comments

| Aspek | Detail |
|-------|--------|
| **Alasan Dipilih** | Komentar lebih panjang & detail, konteks jelas (terkait video berita), gratis via API |
| **Karakteristik Data** | Teks medium-panjang, semi-formal, kontekstual terhadap video |
| **Metode Scraping** | `YouTube Data API v3` (gratis, quota 10.000 units/hari) |
| **Platform** | Google Colab |
| **Volume Target** | 2.000 - 5.000 komentar |
| **Target Video** | Video berita tentang Kejaksaan dari channel: Kompas TV, CNN Indonesia, Metro TV, Narasi, dll. |
| **Periode Data** | 6 bulan terakhir |

**Kelebihan YouTube Comments:**
- Komentar lebih substantif dan detail dibanding tweet
- Konteks jelas (komentar terkait video berita spesifik)
- API resmi gratis dan stabil (YouTube Data API v3)
- Bisa mendapatkan reply threads untuk konteks tambahan
- 139 juta pengguna YouTube di Indonesia (representatif)

**Catatan Scraping di Colab:**
```python
# YouTube Data API v3 - Gratis
# Quota: 10,000 units/hari (1 commentThreads.list = 1 unit)
# Bisa dapat ~10,000 komentar/hari
from googleapiclient.discovery import build
youtube = build('youtube', 'v3', developerKey='YOUR_API_KEY')
```

---

### Perbandingan 2 Sumber Data

| Kriteria | Twitter/X | YouTube Comments |
|----------|-----------|-----------------|
| Panjang teks | Pendek (≤280 char) | Medium-Panjang |
| Formalitas | Sangat informal | Semi-formal |
| Aksesibilitas | Scraping (Selenium) | API resmi (gratis) |
| Konteks | Standalone tweet | Terkait video spesifik |
| Volume per hari | Tergantung isu viral | Stabil |
| Kekayaan aspek | Beragam tapi singkat | Detail per aspek |
| Risiko blocking | Medium (perlu rotating) | Rendah (API resmi) |

**Kombinasi kedua sumber menghasilkan dataset yang:**
- Beragam dari sisi formalitas bahasa
- Komprehensif (opini pendek + panjang)
- Robust untuk training model (variasi input)

---

## Metodologi Aspect Extraction

Karena aspek-aspek terkait Kejaksaan RI **belum terdefinisi secara formal** dalam literatur, digunakan pendekatan **hybrid 3 tahap** untuk menemukan dan memvalidasi aspek:

### Tahap 1: Unsupervised Discovery (LDA Topic Modeling)

```
┌─────────────────────────────────────────────────────────┐
│  INPUT: Data teks yang sudah di-preprocessing            │
│         ↓                                                │
│  [TF-IDF Vectorization]                                  │
│         ↓                                                │
│  [LDA Topic Modeling (k=5 sampai k=15)]                  │
│         ↓                                                │
│  OUTPUT: Cluster topik + top keywords per topik          │
│         ↓                                                │
│  [Coherence Score] → Pilih k optimal                     │
└─────────────────────────────────────────────────────────┘
```

**Tujuan**: Menemukan topik/aspek yang *secara natural* muncul dari data tanpa asumsi awal.

**Tools di Colab:**
```python
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer
import gensim  # alternatif: gensim LdaModel + CoherenceModel
```

**Proses:**
1. Preprocessing teks → TF-IDF matrix
2. Jalankan LDA dengan variasi jumlah topik (k = 5, 7, 10, 12, 15)
3. Hitung **Coherence Score (C_v)** untuk setiap k
4. Pilih k optimal (coherence score tertinggi)
5. Analisis top-10 keywords per topik → interpretasi manual

---

### Tahap 2: Manual Refinement & Validation

Setelah mendapatkan cluster topik dari LDA, lakukan:

1. **Interpretasi topik** → Beri nama aspek berdasarkan keyword dominan
2. **Merge/Split** → Gabungkan topik yang overlap, pisahkan yang terlalu luas
3. **Validasi dengan domain expert** → Konsultasi dengan dosen/ahli hukum
4. **Finalisasi kategori aspek**

**Contoh hasil yang mungkin muncul:**

| Topik LDA (Keywords) | Interpretasi Aspek |
|----------------------|-------------------|
| korupsi, tangkap, tersangka, kasus, OTT | **Pemberantasan Korupsi** |
| jaksa agung, pimpinan, kebijakan, tegas | **Kepemimpinan** |
| sidang, tuntutan, vonis, hukuman, bebas | **Proses Penuntutan** |
| pelayanan, masyarakat, lambat, birokrasi | **Pelayanan Publik** |
| reformasi, digital, transparan, online | **Transparansi & Modernisasi** |
| integritas, suap, oknum, pecat | **Integritas Aparatur** |

> **Catatan**: Aspek-aspek di atas adalah *hipotesis*. Aspek final ditentukan sepenuhnya oleh data (data-driven).

---

### Tahap 3: Supervised Aspect Extraction (IndoBERT)

Setelah aspek terdefinisi, bangun model supervised:

```
┌─────────────────────────────────────────────────────────┐
│  APPROACH: Sequence Labeling (Token Classification)      │
│                                                          │
│  Input:  "Penanganan kasus korupsi sangat lambat"        │
│  Output: [B-ASP] [I-ASP] [I-ASP]  [O]   [O]    [O]     │
│           ↓                                              │
│  Aspek terdeteksi: "Penanganan kasus korupsi"            │
│  Kategori: Pemberantasan Korupsi                         │
│                                                          │
│  MODEL: IndoBERT + Linear CRF Layer                      │
│  FORMAT: BIO Tagging (Begin, Inside, Outside)            │
└─────────────────────────────────────────────────────────┘
```

**Alternatif (lebih sederhana untuk skripsi):**
- **Text Classification** → Klasifikasikan seluruh kalimat ke 1 aspek
- Lebih mudah dilabeli dan ditraining
- Cocok jika 1 kalimat = 1 aspek dominan

```python
# Pendekatan Text Classification (Recommended untuk skripsi)
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(
    'indobenchmark/indobert-base-p1',
    num_labels=len(aspect_categories)  # jumlah aspek dari tahap 2
)
```

---

### Ringkasan Pipeline Aspect Extraction

```
Data Mentah
    ↓
[Preprocessing]
    ↓
[LDA Topic Modeling] ← Unsupervised (menemukan aspek)
    ↓
[Manual Review & Finalisasi Aspek] ← Human-in-the-loop
    ↓
[Labeling Data dengan Aspek Final]
    ↓
[Training IndoBERT Classifier] ← Supervised (mengklasifikasi aspek)
    ↓
[Prediksi Aspek pada Data Baru]
```

---

## Pipeline Lengkap di Google Colab

Semua proses dilakukan di **Google Colab** (gratis/Pro) dengan struktur notebook:

| No | Notebook | Deskripsi | GPU? |
|----|----------|-----------|------|
| 01 | `01_scraping_twitter.ipynb` | Scraping Twitter/X via Selenium headless | Tidak |
| 02 | `02_scraping_youtube.ipynb` | Scraping YouTube via API v3 | Tidak |
| 03 | `03_preprocessing.ipynb` | Cleaning, normalisasi, tokenisasi | Tidak |
| 04 | `04_eda_topic_modeling.ipynb` | EDA + LDA untuk aspect discovery | Tidak |
| 05 | `05_labeling.ipynb` | Semi-auto labeling dengan bantuan LDA | Tidak |
| 06 | `06_aspect_model.ipynb` | Fine-tune IndoBERT aspect classification | **Ya (T4)** |
| 07 | `07_sentiment_model.ipynb` | Fine-tune IndoBERT sentiment classification | **Ya (T4)** |
| 08 | `08_evaluation.ipynb` | Evaluasi, confusion matrix, analisis error | Tidak |
| 09 | `09_visualization.ipynb` | Grafik final, heatmap, dashboard | Tidak |

### Setup Colab

```python
# Cell 1: Install dependencies
!pip install transformers datasets torch selenium webdriver-manager
!pip install google-api-python-client sastrawi nltk gensim wordcloud
!pip install scikit-learn pandas matplotlib seaborn plotly

# Cell 2: Mount Google Drive (untuk menyimpan data)
from google.colab import drive
drive.mount('/content/drive')

# Cell 3: Set working directory
import os
os.makedirs('/content/drive/MyDrive/absa-KRI/data/raw', exist_ok=True)
os.makedirs('/content/drive/MyDrive/absa-KRI/data/processed', exist_ok=True)
os.makedirs('/content/drive/MyDrive/absa-KRI/models', exist_ok=True)
```

---

## Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| Platform Utama | **Google Colab** (Free/Pro) |
| Bahasa Pemrograman | Python 3.10+ |
| Scraping Twitter | Selenium + ChromeDriver (headless) / ntscraper |
| Scraping YouTube | YouTube Data API v3 (`google-api-python-client`) |
| Preprocessing | NLTK, Sastrawi, Regex |
| Topic Modeling | Gensim LDA, scikit-learn |
| Modeling | PyTorch, HuggingFace Transformers |
| Pre-trained Model | `indobenchmark/indobert-base-p1` |
| Visualization | Matplotlib, Seaborn, WordCloud, Plotly |
| Storage | Google Drive |
| Version Control | Git & GitHub |

---

## Struktur Direktori

```
absa-KRI/
├── README.md
├── requirements.txt
├── notebooks/                        # Semua dijalankan di Google Colab
│   ├── 01_scraping_twitter.ipynb
│   ├── 02_scraping_youtube.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_eda_topic_modeling.ipynb
│   ├── 05_labeling.ipynb
│   ├── 06_aspect_model.ipynb
│   ├── 07_sentiment_model.ipynb
│   ├── 08_evaluation.ipynb
│   └── 09_visualization.ipynb
├── data/
│   ├── raw/                          # Data mentah (CSV)
│   │   ├── twitter_raw.csv
│   │   └── youtube_raw.csv
│   ├── processed/                    # Data bersih
│   │   └── combined_clean.csv
│   ├── labeled/                      # Data berlabel aspek + sentimen
│   │   └── labeled_dataset.csv
│   └── splits/                       # Train/val/test
├── models/                           # Model tersimpan
├── results/
│   ├── figures/                      # Grafik & visualisasi
│   ├── lda_topics/                   # Hasil topic modeling
│   └── reports/                      # Laporan metrik
├── docs/
│   ├── annotation_guideline.md       # Panduan anotasi
│   └── aspect_definitions.md         # Definisi aspek final
└── config/
    └── hyperparameters.yaml          # Konfigurasi model
```

---

## Roadmap Detail (2 Bulan)

### BULAN 1: Fondasi & Data

#### Minggu 1 (14 - 20 Mei 2026) - Setup & Studi Literatur
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Setup repo, Colab environment, install dependencies | Repo + Colab siap |
| Sabtu-Minggu | Studi literatur ABSA (review 10+ paper) | Catatan literatur |
| Senin-Selasa | Studi metode: IndoBERT, LDA, Aspect Extraction | Pemahaman teknis |
| Rabu | Finalisasi desain penelitian & konsultasi dosen | Proposal metodologi |

**Deliverable**: Environment siap, pemahaman ABSA + LDA

---

#### Minggu 2 (21 - 27 Mei 2026) - Data Collection (Colab)
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Develop & run Twitter scraper di Colab (Selenium) | `01_scraping_twitter.ipynb` |
| Sabtu-Minggu | Develop & run YouTube scraper di Colab (API v3) | `02_scraping_youtube.ipynb` |
| Senin-Selasa | Jalankan scraping penuh, kumpulkan data | `data/raw/` (target 5000+ data) |
| Rabu | Validasi data, hapus duplikat, initial check | Data mentah tervalidasi |

**Deliverable**: Dataset mentah 5.000-10.000 opini (Twitter + YouTube)

---

#### Minggu 3 (28 Mei - 3 Juni 2026) - Preprocessing & Aspect Discovery
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Implementasi preprocessing pipeline di Colab | `03_preprocessing.ipynb` |
| Sabtu-Minggu | EDA + jalankan LDA Topic Modeling (variasi k) | `04_eda_topic_modeling.ipynb` |
| Senin-Selasa | Analisis coherence score, interpretasi topik | Kandidat aspek |
| Rabu | Finalisasi kategori aspek + konsultasi dosen | `docs/aspect_definitions.md` |

**Deliverable**: Kategori aspek final (data-driven via LDA)

---

#### Minggu 4 (4 - 10 Juni 2026) - Anotasi & Labeling
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Buat annotation guideline | `docs/annotation_guideline.md` |
| Sabtu-Minggu | Labeling batch 1 (1000 data: aspek + sentimen) | `data/labeled/` |
| Senin-Selasa | Labeling batch 2 (1000 data) + cek konsistensi | 2000 data berlabel |
| Rabu | Labeling batch 3 + inter-annotator agreement | 2500-3000 data berlabel |

**Deliverable**: 2.500-3.000 data berlabel (aspek + sentimen)

---

### BULAN 2: Modeling & Penulisan

#### Minggu 5 (11 - 17 Juni 2026) - Model Development
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Split data (70:15:15), baseline model (SVM) | Baseline accuracy |
| Sabtu-Minggu | Fine-tune IndoBERT aspect classification | `06_aspect_model.ipynb` |
| Senin-Selasa | Fine-tune IndoBERT sentiment classification | `07_sentiment_model.ipynb` |
| Rabu | Kombinasi pipeline: aspect → sentiment | End-to-end pipeline |

**Deliverable**: Model ABSA terlatih

---

#### Minggu 6 (18 - 24 Juni 2026) - Eksperimen & Optimasi
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Hyperparameter tuning (lr, batch, epochs) | Log eksperimen |
| Sabtu-Minggu | Variasi eksperimen (frozen/unfrozen layers) | Perbandingan model |
| Senin-Selasa | Evaluasi: accuracy, F1, confusion matrix | `08_evaluation.ipynb` |
| Rabu | Error analysis & model improvement | Model final |

**Deliverable**: Model optimal + metrik evaluasi lengkap

---

#### Minggu 7 (25 Juni - 1 Juli 2026) - Analisis & Visualisasi
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Analisis distribusi sentimen per aspek | `results/figures/` |
| Sabtu-Minggu | Visualisasi: heatmap, bar chart, wordcloud | `09_visualization.ipynb` |
| Senin-Selasa | Interpretasi & implikasi temuan | Draft bab hasil |
| Rabu | Review dengan dosen | Feedback |

**Deliverable**: Analisis lengkap + visualisasi

---

#### Minggu 8 (2 - 8 Juli 2026) - Penulisan & Finalisasi
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Penulisan Bab 1-3 (Pendahuluan, Tinpus, Metodologi) | Draft bab 1-3 |
| Sabtu-Minggu | Penulisan Bab 4 (Hasil & Pembahasan) | Draft bab 4 |
| Senin-Selasa | Penulisan Bab 5 (Kesimpulan) + Abstrak | Draft bab 5 |
| Rabu | Review akhir, formatting | Skripsi draft final |

**Deliverable**: Draft skripsi lengkap

---

## Milestone Summary

```
Minggu 1  ████░░░░░░░░░░░░  Setup & Literatur
Minggu 2  ████████░░░░░░░░  Data Collection (Colab)
Minggu 3  ████████████░░░░  Preprocessing + LDA Aspect Discovery
Minggu 4  ████████████████  Labeling (END BULAN 1)
─────────────────────────────────────────────────
Minggu 5  ████░░░░░░░░░░░░  Model Development
Minggu 6  ████████░░░░░░░░  Eksperimen & Optimasi
Minggu 7  ████████████░░░░  Analisis & Visualisasi
Minggu 8  ████████████████  Penulisan (END BULAN 2)
```

---

## Referensi Utama

1. Pontiki, M., et al. (2016). *SemEval-2016 Task 5: Aspect Based Sentiment Analysis*
2. Wilie, B., et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian NLP*
3. Koto, F., et al. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP*
4. Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*
5. Liu, B. (2012). *Sentiment Analysis and Opinion Mining*
6. Blei, D., Ng, A., & Jordan, M. (2003). *Latent Dirichlet Allocation*
7. Akhtar, M.S., et al. (2017). *Aspect Based Sentiment Analysis: Category Detection and Sentiment Classification for Hindi*

---

## Catatan Penting

- **Google Colab**: Semua proses di Colab. Simpan data di Google Drive agar tidak hilang saat session timeout
- **YouTube API Key**: Daftar di [Google Cloud Console](https://console.cloud.google.com/) (gratis)
- **Twitter Scraping**: Gunakan delay/sleep antar request untuk menghindari blocking
- **Konsultasi rutin**: Bimbingan minimal 1x/minggu
- **GPU**: Aktifkan GPU (T4) di Colab saat training model (Runtime → Change runtime type)
- **Backup**: Push notebook ke GitHub setelah setiap sesi kerja

---

## Quick Start (Google Colab)

```python
# 1. Clone repo ke Colab
!git clone https://github.com/Cendedez/absa-KRI.git
%cd absa-KRI

# 2. Install dependencies
!pip install -r requirements.txt

# 3. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 4. Mulai dari notebook 01
# Buka notebooks/01_scraping_twitter.ipynb
```

---

## Lisensi

MIT License - Lihat [LICENSE](LICENSE) untuk detail.

---

*Last updated: 14 Mei 2026*
