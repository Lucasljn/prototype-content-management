"""Build the BM25 index and the ChromaDB vector store from papers.db (offline, once).

    python build_index.py              # both indexes
    python build_index.py --only bm25  # skip embeddings
"""
import argparse
import time

import db
import llm
from search import build_bm25, chroma_collection, doc_text

BATCH = 32


def build_vectors(papers):
    col = chroma_collection(reset=True)
    t0 = time.time()
    for i in range(0, len(papers), BATCH):
        batch = papers[i:i + BATCH]
        vecs = llm.embed([doc_text(p) for p in batch])
        col.add(ids=[p["id"] for p in batch], embeddings=vecs)
        print(f"\r  encoded {min(i + BATCH, len(papers))}/{len(papers)}", end="", flush=True)
    print(f"\n  {col.count()} vectors stored in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["bm25", "vectors"])
    args = ap.parse_args()

    papers = db.all_papers(db.connect())
    if not papers:
        raise SystemExit("papers.db is empty: run `python harvest.py` first.")
    print(f"{len(papers)} papers in SQLite")
    if args.only != "vectors":
        build_bm25(papers)
        print("  BM25 index saved")
    if args.only != "bm25":
        print(f"Encoding with {llm.EMBED_MODEL} via Ollama...")
        build_vectors(papers)


if __name__ == "__main__":
    main()
