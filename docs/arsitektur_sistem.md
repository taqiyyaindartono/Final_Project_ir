# Arsitektur Sistem Pencarian Lowongan Kerja (BM25 vs Dense Retrieval)

Sistem dirancang menggunakan dua jalur pemrosesan yang membandingkan pencarian leksikal (**Okapi BM25**) dan pencarian semantik (**Dense Retrieval** berbasis *Sentence-Transformers* dan **FAISS**).

## Diagram Indexing Pipeline & Query Pipeline

```mermaid
flowchart TD
    subgraph OFFLINE["A. OFFLINE INDEXING PIPELINE"]
        RAW["Dataset Mentah: data/jobs_clean.csv (3.600 dokumen)"]
        DOC["Pembentukan Dokumen Korpus (doc_id + gabungan kolom teks)"]
        RAW --> DOC

        DOC --> LEX_PREP["Jalur Leksikal (Anggota 1)<br/>Case folding, cleaning, stopword removal, tokenisasi"]
        DOC --> SEM_PREP["Jalur Semantik (Anggota 1)<br/>Light cleaning, konteks kalimat utuh (tanpa stemming)"]

        LEX_PREP --> INV_IDX["Inverted Index & Statistik BM25<br/>(Anggota 2: k1=1.5, b=0.75)"]
        SEM_PREP --> EMB["Model Pretrained Embedding (Anggota 3)<br/>paraphrase-multilingual-MiniLM-L12-v2"]
        EMB --> NORM["Normalisasi Vektor L2"]
        NORM --> FAISS["Indeks Vektor FAISS: IndexFlatIP<br/>(Cosine Similarity, disimpan ke disk)"]
    end

    subgraph ONLINE["B. ONLINE QUERY PIPELINE"]
        Q["Kueri Pengguna (Streamlit UI)"]

        Q --> Q_LEX["Praproses Leksikal"]
        Q_LEX --> BM25_S["search_bm25(query, top_k=10)<br/>Exact Term Matching"]

        Q --> Q_SEM["Praproses Semantik Ringan"]
        Q_SEM --> Q_EMB["Encode Kueri + Normalisasi L2"]
        Q_EMB --> DENSE_S["search_dense(query, top_k=10)<br/>Pencarian FAISS IndexFlatIP"]

        INV_IDX -.-> BM25_S
        FAISS -.-> DENSE_S

        BM25_S --> UI["Antarmuka Streamlit (app.py) & Evaluator<br/>(Top-K doc_id, Skor, Latency, Side-by-Side)"]
        DENSE_S --> UI
    end
