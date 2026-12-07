"""Search engines: BM25 (Part 1), semantic with ChromaDB and hybrid RRF (Part 2)."""
import pickle
import re

from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi

import db
import llm
from config import (BM25_B, BM25_K1, BM25_PATH, CHROMA_COLLECTION, CHROMA_DIR,
                    HYBRID_POOL, RRF_K)

# --------------------------------------------------------------------------- #
# Preprocessing: lowercase -> tokenise -> stop words -> Porter stemming
# --------------------------------------------------------------------------- #
STOP_WORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves
""".split())
_stemmer = PorterStemmer()
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text):
    return [_stemmer.stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOP_WORDS]


def doc_text(paper):
    return f"{paper['title']}. {paper['abstract']}"


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
def build_bm25(papers, path=BM25_PATH):
    data = {"ids": [p["id"] for p in papers],
            "tokens": [tokenize(doc_text(p)) for p in papers]}
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


class BM25Search:
    def __init__(self, path=BM25_PATH):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.ids = data["ids"]
        self.bm25 = BM25Okapi(data["tokens"], k1=BM25_K1, b=BM25_B)

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


# --------------------------------------------------------------------------- #
# Semantic (bge-m3 vectors in ChromaDB, cosine, HNSW)
# --------------------------------------------------------------------------- #
def chroma_collection(reset=False):
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(CHROMA_COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})


class SemanticSearch:
    def __init__(self):
        self.col = chroma_collection()

    def search(self, query, k=10):
        vec = llm.embed([query])[0]
        res = self.col.query(query_embeddings=[vec], n_results=min(k, max(self.col.count(), 1)))
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


# --------------------------------------------------------------------------- #
# Hybrid: Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #
def rrf(*rankings, k=RRF_K):
    """rankings: lists of (id, score) ordered best first. Returns [(id, rrf)]."""
    scores = {}
    for ranking in rankings:
        for rank, (pid, _) in enumerate(ranking, 1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class Engine:
    """One object serving every mode from the same data."""
    MODES = ("bm25", "semantic", "hybrid")

    def __init__(self):
        self.con = db.connect()
        self.bm25 = BM25Search()
        self.semantic = SemanticSearch()

    def rank(self, query, mode="hybrid", k=10):
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode == "semantic":
            return self.semantic.search(query, k)
        if mode == "hybrid":
            return rrf(self.bm25.search(query, HYBRID_POOL),
                       self.semantic.search(query, HYBRID_POOL))[:k]
        raise ValueError(f"unknown mode {mode!r}, expected one of {self.MODES}")

    def search(self, query, mode="hybrid", rewrite=False, k=10):
        used = llm.rewrite_query(query) if rewrite else query
        ranked = self.rank(used, mode, k)
        papers = db.get_many(self.con, [pid for pid, _ in ranked])
        scores = dict(ranked)
        for p in papers:
            p["score"] = round(scores[p["id"]], 4)
            p["url"] = f"https://arxiv.org/abs/{p['id']}"
        return {"query": query, "rewritten": used if rewrite else None,
                "mode": mode, "results": papers}
