# Beyond Keywords: Semantic Search in a Digital Library

Course project for **Content Management, Digital Library and Technology** at Beijing Institute of Technology (BIT).

**Research question:** can semantic search, helped by an LLM, find more relevant papers than keyword search?

The prototype searches about 5,000 arXiv papers from **cs.DL** (Digital Libraries) and **cs.IR** (Information Retrieval). It supports three search modes:

- **BM25** for keyword search,
- **semantic** search with bge-m3 embeddings in ChromaDB,
- **hybrid** search, which fuses both rankings with Reciprocal Rank Fusion.

On top of the search, it has two optional features:

- **Mistral 7B query rewriting**,
- a **RAG assistant** that writes a short answer citing the papers it found.

Everything runs locally on a single laptop, with no cloud service.

| Part | Presenter | Code |
|---|---|---|
| 1. Data & keyword baseline | Lucas Lejeune | `harvest.py`, `db.py`, BM25 in `search.py`, `app.py` |
| 2. Semantic search & LLM | Adam Lubrez | `llm.py`, ChromaDB + RRF in `search.py`, `build_index.py` |
| 3. Interface & evaluation | Alexandre Leroux-Dragoni | `static/index.html`, `eval/` |

## Architecture

```
OFFLINE (once)
  arXiv OAI-PMH ──► harvest.py (clean) ──► SQLite papers.db ──► BM25 index (rank-bm25)
                                                   └──────────► bge-m3 via Ollama ──► ChromaDB (1024-d, cosine, HNSW)
ONLINE (every query)
  index.html ──► FastAPI  /search  /ask
                  ① Mistral rewrites the query (optional)
                  ② hybrid search: BM25 top 50 + semantic top 50, fused by RRF (k = 60)
                  ③ Mistral writes an answer citing [1]–[5]  ──► JSON back to the page
```

## Installation

You need Python 3.10+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/Lucasljn/prototype-content-management.git
cd prototype-content-management
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ollama pull bge-m3      # embedding model (1.2 GB)
ollama pull mistral     # Mistral 7B (4.4 GB)
ollama serve            # if Ollama is not already running
```

## Run

```bash
python harvest.py        # 1. harvest cs.DL + cs.IR since 2024-01-01, clean, save data/papers.db
python build_index.py    # 2. build the BM25 index + encode every paper with bge-m3 into ChromaDB
uvicorn app:app          # 3. open http://localhost:8000
```

`harvest.py` waits a few seconds between requests, as arXiv asks harvesters to do. For a quick test, run `python harvest.py --max-pages 1`.

### API

```
GET /search?q=...&mode=bm25|semantic|hybrid&rewrite=true|false&k=10
GET /ask?q=...&mode=hybrid&rewrite=false     # RAG answer + the 5 sources
```

Example:

```bash
curl "http://localhost:8000/search?q=how+to+suggest+books+to+library+readers&mode=hybrid"
```

## Evaluation

```bash
python eval/make_queries.py --n 30   # Mistral drafts 30 queries from random abstracts
# keep 10 keyword queries + 10 natural questions in eval/queries.json (a 2-query example is there)
python eval/judge.py                 # run the 5 configurations, Mistral grades each pair 0/1/2
python eval/evaluate.py              # P@10, MRR, nDCG@10, plus nDCG by query type
```

`judge.py` also writes `eval/human_check.csv`, a random 20% sample of the pairs for a human to grade.

### Results presented on 21 October 2026 (mean over 20 queries)

| Configuration | P@10 | MRR | nDCG@10 | Keyword q. | Natural q. |
|---|---|---|---|---|---|
| BM25 (baseline) | 0.855 | 1.000 | 0.794 | 0.836 | 0.751 |
| BM25 + rewrite | 0.870 | 1.000 | 0.742 | 0.751 | 0.734 |
| Semantic (bge-m3) | 0.910 | 1.000 | 0.829 | 0.822 | 0.836 |
| **Hybrid (RRF)** | 0.900 | 1.000 | **0.846** | 0.859 | 0.832 |
| Hybrid + rewrite | 0.870 | 1.000 | 0.760 | 0.793 | 0.726 |

The relevance labels come from Mistral acting as a judge and have not been checked by humans. The 20 queries were drafted from specific abstracts, which is why MRR is 1.0 for every configuration.

## Technology choices

| Need | Choice | Alternative |
|---|---|---|
| Metadata | SQLite | PostgreSQL |
| Keywords | rank-bm25 (k1 = 1.5, b = 0.75, Porter stemming) | Elasticsearch |
| Vectors | ChromaDB (HNSW, cosine) | FAISS |
| Models | Ollama (local) | Cloud API |
| Embeddings | bge-m3 (1024-d, 8,192 tokens) | all-minilm, nomic-embed-text |
| LLM | Mistral 7B (temperature 0.2) | Llama 3 8B, Qwen2.5 7B |

All settings, including model names, the Ollama URL and the OAI-PMH endpoint, are in `config.py` and can be overridden with environment variables.

## Note

This repository is a **rebuild** of the prototype we presented. The original code was lost when a laptop broke. The rebuild follows the design described in the presentation, so the numbers you get may differ slightly from the table above.
