import pickle
import pandas as pd
import streamlit as st
from src.bm25_retriever import BM25Retriever
from src.evaluator import (
    evaluate,
    file_size_mb,
    load_qrels,
    load_queries,
    significance,
    summarize,
)

try:
    from src.dense_retriever import search_dense
    DENSE_READY = True
except ImportError:
    DENSE_READY = False

CORPUS = "data/corpus_ready.csv"
FAISS_INDEX = "data/faiss_dense.index"

st.set_page_config(page_title="Job Search: BM25 vs Dense", layout="wide")


@st.cache_resource
def get_bm25():
    return BM25Retriever(CORPUS)


@st.cache_data
def get_snippets():
    df = pd.read_csv(CORPUS)
    return dict(zip(df["job_id"], df["document_text"]))


@st.cache_data
def get_evaluation_table():
    queries, qrels = load_queries(), load_qrels()
    bm25_eval = BM25Retriever(CORPUS)
    bm25_df = evaluate(bm25_eval.search, queries, qrels)
    bm25_size = f"{len(pickle.dumps(bm25_eval.bm25)) / 1e6:.2f} MB"

    if not DENSE_READY:
        summary = bm25_df.drop(columns="qid").mean()
        rows = [
            {"Metriks": "nDCG@10", "BM25": f"{summary['nDCG@10']:.4f}", "Dense": "-", "P (Wilcoxon)": "-"},
            {"Metriks": "MAP", "BM25": f"{summary['MAP']:.4f}", "Dense": "-", "P (Wilcoxon)": "-"},
            {"Metriks": "MRR", "BM25": f"{summary['MRR']:.4f}", "Dense": "-", "P (Wilcoxon)": "-"},
            {"Metriks": "P@10", "BM25": f"{summary['P@10']:.4f}", "Dense": "-", "P (Wilcoxon)": "-"},
            {"Metriks": "Latensi rata-rata", "BM25": f"{summary['latency_ms']:.2f} ms", "Dense": "-", "P (Wilcoxon)": "-"},
            {"Metriks": "Ukuran Index", "BM25": bm25_size, "Dense": "-", "P (Wilcoxon)": "-"},
        ]
        return pd.DataFrame(rows)

    search_dense("warmup", 1)
    dense_df = evaluate(search_dense, queries, qrels)
    summary = summarize(BM25=bm25_df, Dense=dense_df)
    dense_size = f"{file_size_mb(FAISS_INDEX):.2f} MB"

    rows = []
    for m in ["nDCG@10", "MAP", "MRR", "P@10"]:
        p_val = significance(bm25_df, dense_df, m)
        rows.append({
            "Metriks": m,
            "BM25": f"{summary.loc[m, 'BM25']:.4f}",
            "Dense": f"{summary.loc[m, 'Dense']:.4f}",
            "P (Wilcoxon)": f"{p_val:.3f}",
        })

    rows.append({
        "Metriks": "Latensi rata-rata",
        "BM25": f"{summary.loc['latency_ms', 'BM25']:.2f} ms",
        "Dense": f"{summary.loc['latency_ms', 'Dense']:.2f} ms",
        "P (Wilcoxon)": "-",
    })
    rows.append({
        "Metriks": "Ukuran Index",
        "BM25": bm25_size,
        "Dense": dense_size,
        "P (Wilcoxon)": "-",
    })
    return pd.DataFrame(rows)


snippets = get_snippets()
bm25 = get_bm25()


def show(results):
    if not results:
        st.info("Tidak ada hasil.")
        return
    st.caption(f"Latensi: {results[0]['latency_ms']:.2f} ms")
    for r in results:
        title = f"{r['rank']}. {r['job_title']} | {r['city']} | {r['work_mode']} (skor {r['score']:.4f})"
        with st.expander(title):
            st.write(f"**ID:** {r['job_id']}  \n**Gaji (mid):** Rp {int(r['salary_mid_idr']):,}")
            st.write(snippets.get(r["job_id"], "")[:400])


st.title("Pencarian Lowongan Kerja & Magang")
query = st.text_input("Kueri", "python developer remote")
method = st.radio("Metode", ["BM25", "Dense Retrieval", "Side-by-Side"], horizontal=True)
k = st.slider("Top-k", 1, 20, 10)

if st.button("Cari") and query.strip():
    if method == "BM25":
        show(bm25.search(query, k))
    elif not DENSE_READY:
        st.warning("Dense Retrieval belum tersedia (menunggu src/dense_retriever.py dari Anggota 3).")
        if method == "Side-by-Side":
            st.subheader("BM25")
            show(bm25.search(query, k))
    elif method == "Dense Retrieval":
        show(search_dense(query, k))
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("BM25")
            show(bm25.search(query, k))
        with c2:
            st.subheader("Dense")
            show(search_dense(query, k))

st.divider()
with st.expander("Ringkasan Hasil Evaluasi Kuantitatif (20 Kueri Uji)", expanded=True):
    st.dataframe(get_evaluation_table(), use_container_width=True, hide_index=True)
    st.caption("Catatan: Nilai p > 0.05 menunjukkan selisih skor keseluruhan belum signifikan secara statistik karena BM25 unggul di exact keyword sedangkan Dense unggul di semantic synonym.")