# Sistem Information Retrieval Lowongan Kerja Indonesia

Proyek akhir mata kuliah Information Retrieval (IR) yang mengimplementasikan dan membandingkan dua pendekatan untuk pencarian lowongan kerja di Indonesia: Baseline (BM25) dan Dense Retrieval.

---
## Deskripsi Proyek

Pencarian lowongan kerja melibatkan kueri yang spesifik maupun berbasis makna. Proyek ini membangun *pipeline* IR menggunakan korpus berisi 3.600 dokumen lowongan kerja di pasar teknologi Indonesia untuk mengevaluasi kelebihan dan kekurangan pencocokan berbasis kata kunci (*exact term matching*) dibandingkan pencocokan berbasis vektor semantik (*dense embeddings*).

### Fitur Utama
* **Praproses Korpus Terstandar:** Menggabungkan atribut lowongan (judul posisi, keahlian, *tools*, industri, lokasi, dan mode kerja) sambil mempertahankan simbol teknis seperti `C++` dan `C#`.
* **Lexical Retrieval (BM25):** Peringkat dokumen cepat berbasis frekuensi kata menggunakan algoritma Okapi BM25.
* **Dense Retrieval:** Pencarian semantik menggunakan model *Sentence-Transformers* dan indeks kemiripan vektor untuk menangkap sinonim dan konteks kalimat.
* **Evaluasi Terukur:** Perbandingan performa kedua model menggunakan metrik standar IR ($\text{Precision@k}$, $\text{Recall@k}$, $\text{MRR}$, $\text{MAP}$, dan $\text{nDCG@k}$) berdasarkan $\ge 20$ kueri uji dan *relevance judgement* (`qrels.csv`).
* **Antarmuka Interaktif:** Aplikasi web berbasis Streamlit untuk menguji dan membandingkan hasil pencarian kedua metode secara berdampingan.

---

## Sumber & Etika Dataset

* **Dataset:** Indonesia Tech & Remote Jobs Market 2026 (`data/jobs_clean.csv`), bersumber dari dataset publik Kaggle.
* **Statistik Korpus** (`data/corpus_ready.csv`):
  * Total dokumen: `3.600` lowongan kerja
  * Rata-rata panjang dokumen bersih: `21,79` token (rentang `15–29` token)
* **Kepatuhan Etika & Privasi:** Dataset menggunakan data publik terstruktur dan tidak memuat informasi identitas pribadi (*Personally Identifiable Information* / PII) pelamar maupun perekrut individu.

---

## Struktur Repositori

```text
Final_Project_ir/
├── data/
│   ├── jobs_clean.csv           # Dataset mentah awal (3.600 lowongan)
│   ├── corpus_ready.csv         # Korpus hasil praproses siap indeks
│   ├── queries.csv              # Daftar >= 20 kueri uji (leksikal & semantik)
│   └── qrels.csv                # Label penilaian relevansi manual (ground truth)
├── notebooks/
│   ├── 01_eda_corpus.ipynb      # Eksplorasi data & eksperimen praproses korpus
│   ├── 02_bm25_baseline.ipynb   # Eksperimen baseline leksikal BM25
│   ├── 03_dense_retrieval.ipynb # Eksperimen embedding & Dense Retrieval
│   └── 04_evaluation.ipynb      # Eksperimen perhitungan metrik evaluasi
├── src/
│   ├── __init__.py              # Penanda paket modul Python
│   ├── preprocessing.py         # Modul pembersihan teks & tokenisasi
│   ├── bm25_retriever.py        # Modul indexing & ranking BM25
│   ├── dense_retriever.py       # Modul embedding & ranking Dense Retrieval
│   └── evaluator.py             # Modul perhitungan metrik evaluasi IR
├── app.py                       # Aplikasi antarmuka pencarian (Streamlit)
├── .gitignore                   # Daftar file/folder lokal yang diabaikan Git
├── requirements.txt             # Daftar pustaka Python untuk reprodusibilitas
└── README.md                    # Dokumentasi proyek
```

---

## Panduan Instalasi & Reprodusibilitas

Ikuti langkah berikut untuk menjalankan proyek di lingkungan lokal:

### 1. Clone Repositori
```bash
git clone https://github.com/taqiyyaindartono/Final_Project_ir.git
cd Final_Project_ir
```

### 2. Buat dan Aktifkan Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instal Dependensi
```bash
pip install -r requirements.txt
```

---

## Cara Menjalankan Program

1. **Membangun Ulang Korpus & Menguji Praproses (Opsional):**
   File `data/corpus_ready.csv` sudah tersedia di repositori. Untuk membangun ulang korpus atau menguji tokenisasi kueri secara mandiri:
   ```bash
   python src/preprocessing.py
   ```

2. **Menjalankan Pengujian Model Retrieval:**
   ```bash
   python src/bm25_retriever.py
   python src/dense_retriever.py
   ```

3. **Menjalankan Evaluasi Metrik:**
   ```bash
   python src/evaluator.py
   ```

4. **Menjalankan Antarmuka Web (Streamlit):**
   ```bash
   streamlit run app.py
   ```

---

## Pembagian Tugas Kelompok

| Peran | Nama Anggota | Akun GitHub | Tanggung Jawab Utama |
| :--- | :--- | :--- | :--- |
| **Anggota 1** | Fauzan Rahmatullah | `@fauzanrahmatullah` | Arsitek Sistem, Pengelola Korpus (`01_corpus.ipynb`, `src/preprocessing.py`), Dokumentasi & Analisis Etika |
| **Anggota 2** | *Moch. Khorifudin Ardiansyah* | `@Corefdynn` | Implementasi Baseline Leksikal BM25 (`02_bm25_baseline.ipynb`, `src/bm25_retriever.py`) |
| **Anggota 3** | *Taqiyya Indartono* | `@taqiyyaindartono` | Implementasi Dense Retrieval & Vector Search (`03_dense_retrieval.ipynb`, `src/dense_retriever.py`) |
| **Anggota 4** | *Dandy Totti Firmansyah* | `@CassianZXone` | Evaluasi Metrik IR, Pengelolaan `queries.csv` & `qrels.csv`, serta Antarmuka Streamlit (`src/evaluator.py`, `app.py`) |