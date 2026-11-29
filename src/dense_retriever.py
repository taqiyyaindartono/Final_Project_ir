import time
from pathlib import Path
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_PATH = ROOT_DIR / "data" / "corpus_ready.csv"
DEFAULT_INDEX_PATH = ROOT_DIR / "data" / "faiss_dense.index"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class DenseRetriever:
    def __init__(
        self,
        corpus_path: str | Path = DEFAULT_CORPUS_PATH,
        index_path: str | Path = DEFAULT_INDEX_PATH,
        model_name: str = MODEL_NAME,
    ):
        self.corpus_path = Path(corpus_path)
        self.index_path = Path(index_path)
        self.model_name = model_name

        self.df = pd.read_csv(self.corpus_path)
        self.df["document_text"] = self.df["document_text"].fillna("").astype(str)
        self.model = SentenceTransformer(self.model_name)
        self.index = self._load_or_build_index()

    def _load_or_build_index(self) -> faiss.Index:
        if self.index_path.exists():
            index = faiss.read_index(str(self.index_path))
            if index.ntotal == len(self.df):
                return index

        embeddings = self.model.encode(
            self.df["document_text"].tolist(),
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        return index

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if not query or not query.strip():
            return []

        t0 = time.perf_counter()
        q_vec = self.model.encode(
            [query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        k = min(int(top_k), len(self.df))
        scores, indices = self.index.search(q_vec, k)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            row = self.df.iloc[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "job_id": str(row["job_id"]),
                    "job_title": str(row["job_title"]),
                    "city": str(row["city"]),
                    "work_mode": str(row["work_mode"]),
                    "salary_mid_idr": int(row["salary_mid_idr"]),
                    "score": float(score),
                    "latency_ms": float(latency_ms),
                }
            )
        return results


_RETRIEVER_INSTANCE: DenseRetriever | None = None


def _get_retriever() -> DenseRetriever:
    global _RETRIEVER_INSTANCE
    if _RETRIEVER_INSTANCE is None:
        _RETRIEVER_INSTANCE = DenseRetriever()
    return _RETRIEVER_INSTANCE


def search_dense(query: str, top_k: int = 10) -> list[dict]:
    return _get_retriever().search(query, top_k=top_k)
