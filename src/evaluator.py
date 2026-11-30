import os
import numpy as np
import pandas as pd
import psutil
from scipy.stats import wilcoxon

def load_queries(path="data/queries.csv"):
    """queries.csv: query_id,query_text,category -> kolom dinormalkan jadi qid,query,category"""
    df = pd.read_csv(path, dtype=str)
    return df.rename(columns={"query_id": "qid", "query_text": "query"})


def load_qrels(path="data/qrels.csv"):
    """qrels.csv: query_id,job_id,relevance (0/1/2)"""
    df = pd.read_csv(path, dtype={"query_id": str, "job_id": str})
    df = df.rename(columns={"query_id": "qid"})
    qrels = {}
    for r in df.itertuples():
        qrels.setdefault(r.qid, {})[r.job_id] = int(r.relevance)
    return qrels

def _dcg(rels):
    rels = np.asarray(rels, dtype=float)
    return float(np.sum((2 ** rels - 1) / np.log2(np.arange(2, len(rels) + 2))))


def ndcg_at_k(ranked, qrel, k=10):
    gains = [qrel.get(d, 0) for d in ranked[:k]]
    idcg = _dcg(sorted(qrel.values(), reverse=True)[:k])
    return _dcg(gains) / idcg if idcg > 0 else 0.0


def average_precision(ranked, qrel, k=10, th=1):
    hits, s = 0, 0.0
    for i, d in enumerate(ranked[:k], 1):
        if qrel.get(d, 0) >= th:
            hits += 1
            s += hits / i
    n_rel = sum(1 for v in qrel.values() if v >= th)
    return s / n_rel if n_rel else 0.0


def reciprocal_rank(ranked, qrel, k=10, th=1):
    for i, d in enumerate(ranked[:k], 1):
        if qrel.get(d, 0) >= th:
            return 1.0 / i
    return 0.0


def precision_at_k(ranked, qrel, k=10, th=1):
    return sum(1 for d in ranked[:k] if qrel.get(d, 0) >= th) / k

def evaluate(search_fn, queries_df, qrels, k=10):
    """
    search_fn(query, top_k) -> list[dict] dengan key 'job_id', 'score', 'latency_ms'
    (format yang sama dengan BM25Retriever.search milik Anggota 2).
    """
    rows = []
    for r in queries_df.itertuples():
        out = search_fn(r.query, k)
        ranked = [str(x["job_id"]) for x in out]
        latency = out[0]["latency_ms"] if out else 0.0
        qrel = qrels.get(str(r.qid), {})
        rows.append({
            "qid": str(r.qid),
            "nDCG@10": ndcg_at_k(ranked, qrel, k),
            "MAP": average_precision(ranked, qrel, k),
            "MRR": reciprocal_rank(ranked, qrel, k),
            "P@10": precision_at_k(ranked, qrel, k),
            "latency_ms": latency,
        })
    return pd.DataFrame(rows)


def summarize(**dfs):
    """summarize(BM25=bm25_df, Dense=dense_df) -> tabel rata-rata metrik"""
    return pd.DataFrame({n: d.drop(columns="qid").mean() for n, d in dfs.items()})


def significance(df_a, df_b, metric="nDCG@10"):
    """p-value Wilcoxon signed-rank pada skor per kueri."""
    return float(wilcoxon(df_a[metric], df_b[metric]).pvalue)

def file_size_mb(path):
    return os.path.getsize(path) / 1e6


def process_memory_mb():
    return psutil.Process().memory_info().rss / 1e6



if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.bm25_retriever import BM25Retriever
    from src.dense_retriever import search_dense

    queries, qrels = load_queries(), load_qrels()
    bm25 = BM25Retriever("data/corpus_ready.csv")
    search_dense("warmup", 1)

    bm25_df = evaluate(bm25.search, queries, qrels)
    dense_df = evaluate(search_dense, queries, qrels)

    print(summarize(BM25=bm25_df, Dense=dense_df).round(4))
    for m in ["nDCG@10", "MAP", "MRR", "P@10"]:
        print(f"{m}: p-value Wilcoxon = {significance(bm25_df, dense_df, m):.4f}")
    print(f"Ukuran indeks FAISS (MB): {file_size_mb('data/faiss_dense.index'):.2f}")
