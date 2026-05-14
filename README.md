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

## Metodologi

```
┌─────────────────────────────────────────────────────────────────┐
│                    PIPELINE ABSA                                  │
│                                                                   │
│  [Data Collection] → [Preprocessing] → [Aspect Extraction]       │
│         ↓                                                         │
│  [Sentiment Classification] → [Evaluation] → [Visualization]     │
└─────────────────────────────────────────────────────────────────┘
```

### 1. Pengumpulan Data
- **Sumber**: Twitter/X, Instagram, YouTube Comments, Portal Berita Online, Reddit
- **Keyword**: "Kejaksaan", "Jaksa Agung", "Kejagung", "Kejaksaan Negeri", "penuntutan", dll.
- **Tools**: Tweepy, Selenium, BeautifulSoup, API resmi platform
- **Target**: Minimal 5.000 - 10.000 data opini

### 2. Preprocessing
- Case folding (lowercase)
- Tokenisasi
- Normalisasi slang/singkatan (bahasa Indonesia informal)
- Stopword removal
- Stemming/Lemmatisasi (Sastrawi)

### 3. Aspect Extraction
- Pendekatan: Supervised learning / Rule-based + ML hybrid
- Kategori aspek yang diidentifikasi:
  - **Kinerja Penuntutan** (penanganan kasus, tuntutan hukum)
  - **Transparansi & Akuntabilitas** (keterbukaan informasi, laporan publik)
  - **Kepemimpinan** (Jaksa Agung, pejabat tinggi)
  - **Pelayanan Publik** (layanan hukum masyarakat)
  - **Pemberantasan Korupsi** (penindakan, pencegahan)
  - **Profesionalisme** (integritas, etika jaksa)
  - **Reformasi Birokrasi** (modernisasi, digitalisasi)

### 4. Sentiment Classification
- Model: IndoBERT / IndoNLU / Fine-tuned BERT multilingual
- Kelas sentimen: Positif, Negatif, Netral
- Training dengan labeled dataset

### 5. Evaluasi
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Cross-validation (k-fold)

---

## Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| Bahasa Pemrograman | Python 3.10+ |
| Data Collection | Tweepy, Selenium, BeautifulSoup4, Requests |
| Preprocessing | NLTK, Sastrawi, Regex |
| Modeling | PyTorch / TensorFlow, HuggingFace Transformers |
| Pre-trained Model | IndoBERT, indobenchmark/indobert-base-p1 |
| Visualization | Matplotlib, Seaborn, WordCloud, Plotly |
| Notebook | Jupyter Notebook / Google Colab |
| Version Control | Git & GitHub |
| Experiment Tracking | Weights & Biases (opsional) |

---

## Struktur Direktori (Rencana)

```
absa-KRI/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                    # Data mentah hasil scraping
│   ├── processed/              # Data setelah preprocessing
│   ├── labeled/                # Data yang sudah dilabeli
│   └── splits/                 # Train/val/test split
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_labeling.ipynb
│   ├── 05_modeling.ipynb
│   └── 06_evaluation.ipynb
├── src/
│   ├── scraper/                # Script scraping data
│   ├── preprocessing/          # Module preprocessing
│   ├── models/                 # Model ABSA
│   ├── evaluation/             # Evaluasi & metrik
│   └── utils/                  # Helper functions
├── models/                     # Saved models
├── results/                    # Output hasil analisis
│   ├── figures/
│   └── reports/
├── docs/                       # Dokumentasi tambahan
└── config/                     # Konfigurasi hyperparameter
```

---

## Roadmap Detail (2 Bulan)

### BULAN 1: Fondasi & Data

#### Minggu 1 (14 - 20 Mei 2026) - Setup & Studi Literatur
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Setup repository, environment, dan dependencies | Repo siap, `requirements.txt` |
| Sabtu-Minggu | Studi literatur ABSA (paper review minimal 10 paper) | Catatan literatur |
| Senin-Selasa | Studi metode: IndoBERT, Aspect Extraction techniques | Pemahaman teknis |
| Rabu | Finalisasi desain penelitian & konsultasi dosen | Proposal metodologi |

**Deliverable**: Environment siap, pemahaman mendalam tentang ABSA

---

#### Minggu 2 (21 - 27 Mei 2026) - Data Collection
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Develop scraper Twitter/X (Tweepy/Selenium) | `src/scraper/twitter_scraper.py` |
| Sabtu-Minggu | Develop scraper portal berita & YouTube | `src/scraper/news_scraper.py` |
| Senin-Selasa | Jalankan scraping, kumpulkan data mentah | `data/raw/` (target 5000+ data) |
| Rabu | Validasi data, hapus duplikat, initial EDA | `notebooks/01_data_collection.ipynb` |

**Deliverable**: Dataset mentah minimal 5.000 opini terkumpul

---

#### Minggu 3 (28 Mei - 3 Juni 2026) - Preprocessing & EDA
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Implementasi pipeline preprocessing | `src/preprocessing/` |
| Sabtu-Minggu | Normalisasi slang, stemming, cleaning | Data bersih di `data/processed/` |
| Senin-Selasa | EDA: distribusi kata, wordcloud, statistik deskriptif | `notebooks/02_eda.ipynb` |
| Rabu | Definisi kategori aspek final berdasarkan EDA | Dokumen kategori aspek |

**Deliverable**: Data bersih dan siap dilabeli, insight awal dari EDA

---

#### Minggu 4 (4 - 10 Juni 2026) - Anotasi & Labeling
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Buat guideline anotasi (aspek + sentimen) | `docs/annotation_guideline.md` |
| Sabtu-Minggu | Labeling data batch 1 (manual, 1000 data) | `data/labeled/batch1.csv` |
| Senin-Selasa | Labeling data batch 2 (1000 data) + inter-annotator agreement | `data/labeled/batch2.csv` |
| Rabu | Labeling batch 3 + validasi konsistensi | `data/labeled/batch3.csv` |

**Deliverable**: Minimal 2.000-3.000 data berlabel (aspek + sentimen)

> **Tips**: Gunakan tools seperti Label Studio atau Doccano untuk mempercepat proses anotasi

---

### BULAN 2: Modeling & Penulisan

#### Minggu 5 (11 - 17 Juni 2026) - Model Development
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Split data (train/val/test 70:15:15) | `data/splits/` |
| Sabtu-Minggu | Implementasi baseline model (TF-IDF + SVM/NB) | `notebooks/05_modeling.ipynb` |
| Senin-Selasa | Fine-tune IndoBERT untuk Aspect Extraction | `src/models/aspect_model.py` |
| Rabu | Fine-tune IndoBERT untuk Sentiment Classification | `src/models/sentiment_model.py` |

**Deliverable**: Model ABSA (aspect extraction + sentiment classification) terlatih

---

#### Minggu 6 (18 - 24 Juni 2026) - Eksperimen & Optimasi
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Hyperparameter tuning (learning rate, batch size, epochs) | Log eksperimen |
| Sabtu-Minggu | Eksperimen variasi model (BERT-base vs large, frozen vs unfrozen) | Perbandingan model |
| Senin-Selasa | Evaluasi: accuracy, F1, confusion matrix | `notebooks/06_evaluation.ipynb` |
| Rabu | Analisis error & perbaikan model | Model final tersimpan |

**Deliverable**: Model optimal dengan metrik evaluasi lengkap

---

#### Minggu 7 (25 Juni - 1 Juli 2026) - Analisis & Visualisasi
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Analisis hasil: distribusi sentimen per aspek | `results/figures/` |
| Sabtu-Minggu | Visualisasi: grafik, heatmap, dashboard | Grafik publikasi-ready |
| Senin-Selasa | Interpretasi hasil & implikasi temuan | Draft bab hasil |
| Rabu | Review keseluruhan hasil dengan dosen | Feedback & revisi |

**Deliverable**: Analisis lengkap dengan visualisasi profesional

---

#### Minggu 8 (2 - 8 Juli 2026) - Penulisan & Finalisasi
| Hari | Aktivitas | Output |
|------|-----------|--------|
| Kamis-Jumat | Penulisan Bab 1-3 (Pendahuluan, Tinjauan Pustaka, Metodologi) | Draft bab 1-3 |
| Sabtu-Minggu | Penulisan Bab 4 (Hasil & Pembahasan) | Draft bab 4 |
| Senin-Selasa | Penulisan Bab 5 (Kesimpulan & Saran) + Abstrak | Draft bab 5 |
| Rabu | Review akhir, formatting, perbaikan | Skripsi draft final |

**Deliverable**: Draft skripsi lengkap siap review dosen pembimbing

---

## Milestone Summary

```
Minggu 1  ████░░░░░░░░░░░░  Setup & Literatur
Minggu 2  ████████░░░░░░░░  Data Collection
Minggu 3  ████████████░░░░  Preprocessing & EDA
Minggu 4  ████████████████  Labeling (END BULAN 1)
─────────────────────────────────────────────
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

---

## Catatan Penting

- **Konsultasi rutin**: Jadwalkan bimbingan minimal 1x/minggu dengan dosen pembimbing
- **Backup data**: Selalu push ke GitHub dan backup lokal
- **Ethical consideration**: Pastikan data yang dikumpulkan tidak melanggar privasi (anonimisasi jika perlu)
- **Realistic scope**: Jika waktu tidak cukup, prioritaskan kualitas model daripada kuantitas data
- **GPU Access**: Gunakan Google Colab Pro atau Kaggle untuk training model transformer

---

## Quick Start

```bash
# Clone repository
git clone https://github.com/Cendedez/absa-KRI.git
cd absa-KRI

# Buat virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Jalankan notebook
jupyter notebook
```

---

## Kontribusi

Proyek ini merupakan bagian dari penelitian skripsi. Untuk pertanyaan atau diskusi, silakan buat issue di repository ini.

---

## Lisensi

MIT License - Lihat [LICENSE](LICENSE) untuk detail.

---

*Last updated: 14 Mei 2026*
