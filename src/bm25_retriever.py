import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

# Memastikan root proyek terbaca saat file dijalankan langsung dari terminal
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import preprocess_text


class BM25Retriever:
    """Mesin pencari baseline leksikal menggunakan algoritma Okapi BM25."""

    def __init__(
        self,
        corpus_path: str | Path = PROJECT_ROOT / "data" / "corpus_ready.csv",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.corpus_path = Path(corpus_path)
        self.df = pd.read_csv(self.corpus_path)
        self.df["clean_text"] = self.df["clean_text"].fillna("").astype(str)

        self.doc_ids = self.df["job_id"].tolist()
        self.tokenized_corpus = [doc.split() for doc in self.df["clean_text"]]

        self.k1 = k1
        self.b = b
        self.inverted_index = self._build_inverted_index()
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)

    def _build_inverted_index(self) -> dict[str, dict[str, int]]:
        """Membangun struktur inverted index (term -> {job_id: frekuensi})."""
        inv_idx: dict[str, dict[str, int]] = defaultdict(dict)
        for doc_id, tokens in zip(self.doc_ids, self.tokenized_corpus):
            for token in tokens:
                inv_idx[token][doc_id] = inv_idx[token].get(doc_id, 0) + 1
        return dict(inv_idx)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Mencari dan meranking top-k lowongan kerja berdasarkan skor BM25."""
        start_time = time.perf_counter()

        # Menggunakan fungsi praproses yang seragam dengan korpus Anggota 1
        query_tokens = preprocess_text(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            row = self.df.iloc[idx]
            results.append({
                "rank": rank,
                "job_id": row["job_id"],
                "job_title": row.get("job_title", ""),
                "city": row.get("city", ""),
                "work_mode": row.get("work_mode", ""),
                "salary_mid_idr": row.get("salary_mid_idr", 0),
                "score": round(float(scores[idx]), 4),
                "latency_ms": round(float(elapsed_ms), 4),
            })
        return results


# Cache instance agar inisialisasi korpus tidak diulang jika dipanggil lewat fungsi
_DEFAULT_RETRIEVER: BM25Retriever | None = None


def search_bm25(
    query: str,
    top_k: int = 10,
    corpus_path: str | Path = PROJECT_ROOT / "data" / "corpus_ready.csv",
) -> list[dict]:
    """Fungsi pembantu praktis untuk dipanggil dari evaluator.py maupun app.py."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None or Path(corpus_path) != _DEFAULT_RETRIEVER.corpus_path:
        _DEFAULT_RETRIEVER = BM25Retriever(corpus_path=corpus_path)
    return _DEFAULT_RETRIEVER.search(query=query, top_k=top_k)


if __name__ == "__main__":
    retriever = BM25Retriever()
    print(f"Total dokumen terindeks : {len(retriever.doc_ids)}")
    print(f"Total kosakata unik     : {len(retriever.inverted_index)} term\n")

    sample_query = "Data Analyst SQL Python Jakarta"
    print(f"Hasil pencarian untuk kueri: '{sample_query}'")
    for item in retriever.search(sample_query, top_k=5):
        print(
            f"#{item['rank']} | {item['job_id']} | {item['job_title']} "
            f"({item['city']} - {item['work_mode']}) | Skor: {item['score']}"
        )
