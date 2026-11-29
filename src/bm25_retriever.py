import re
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from rank_bm25 import BM25Okapi

# Stopwords bahasa Inggris standar sesuai praproses korpus Anggota 1
ENGLISH_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do',
    'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because',
    'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
    'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
    'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
    'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
    'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't',
    'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll',
    'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn',
    "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
    "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't",
    'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't",
    'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}


class BM25Retriever:
    def __init__(self, corpus_path: str, k1: float = 1.5, b: float = 0.75):
        self.df = pd.read_csv(corpus_path)
        self.df['clean_text'] = self.df['clean_text'].fillna('')
        self.doc_ids = self.df['job_id'].tolist()
        self.tokenized_corpus = [doc.split() for doc in self.df['clean_text']]
        
        self.k1 = k1
        self.b = b
        self.inverted_index = self._build_inverted_index()
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)

    def _build_inverted_index(self):
        inv_idx = defaultdict(dict)
        for doc_id, tokens in zip(self.doc_ids, self.tokenized_corpus):
            for token in tokens:
                inv_idx[token][doc_id] = inv_idx[token].get(doc_id, 0) + 1
        return inv_idx

    @staticmethod
    def preprocess_query(query: str):
        text = query.lower()
        text = re.sub(r'[^a-z0-9\s\+\#]', ' ', text)
        tokens = text.split()
        return [t for t in tokens if t not in ENGLISH_STOPWORDS and len(t) > 1]

    def search(self, query: str, top_k: int = 10):
        start_time = time.perf_counter()
        query_tokens = self.preprocess_query(query)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            row = self.df.iloc[idx]
            results.append({
                "rank": rank,
                "job_id": row['job_id'],
                "job_title": row.get('job_title', ''),
                "city": row.get('city', ''),
                "work_mode": row.get('work_mode', ''),
                "salary_mid_idr": row.get('salary_mid_idr', 0),
                "score": float(scores[idx]),
                "latency_ms": float(elapsed_ms)
            })
        return results


def search_bm25(query: str, top_k: int = 10, corpus_path: str = "data/corpus_ready.csv"):
    retriever = BM25Retriever(corpus_path=corpus_path)
    return retriever.search(query=query, top_k=top_k)
