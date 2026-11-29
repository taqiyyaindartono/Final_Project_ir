import pandas as pd
import streamlit as st
from src.bm25_retriever import BM25Retriever

try:
    from src.dense_retriever import search_dense
    DENSE_READY = True
except ImportError:
    DENSE_READY = False

CORPUS = "data/corpus_ready.csv"

st.set_page_config(page_title="Job Search: BM25 vs Dense", layout="wide")


@st.cache_resource
def get_bm25():
    return BM25Retriever(CORPUS)


@st.cache_data
def get_snippets():
    df = pd.read_csv(CORPUS)
    return dict(zip(df["job_id"], df["document_text"]))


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
