"""Local API + interface.

    uvicorn app:app --reload        # then open http://localhost:8000
"""
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

import llm
from config import RAG_TOP, ROOT
from search import Engine

app = FastAPI(title="Beyond Keywords - Semantic Search in a Digital Library")


@lru_cache(maxsize=1)
def engine():
    return Engine()


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/search")
def search(q: str = Query(..., min_length=1),
           mode: str = Query("hybrid", pattern="^(bm25|semantic|hybrid)$"),
           rewrite: bool = False,
           k: int = Query(10, ge=1, le=100)):
    t0 = time.perf_counter()
    try:
        out = engine().search(q, mode=mode, rewrite=rewrite, k=k)
    except Exception as e:  # Ollama not running, index missing...
        raise HTTPException(503, f"search failed: {e}")
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


@app.get("/ask")
def ask(q: str = Query(..., min_length=1),
        mode: str = Query("hybrid", pattern="^(bm25|semantic|hybrid)$"),
        rewrite: bool = False,
        rewritten: str | None = Query(None, description="reuse a rewrite already shown to the user")):
    t0 = time.perf_counter()
    try:
        if rewritten:
            res = engine().search(rewritten, mode=mode, rewrite=False, k=RAG_TOP)
            res["rewritten"] = rewritten
        else:
            res = engine().search(q, mode=mode, rewrite=rewrite, k=RAG_TOP)
        text = llm.answer(q, res["results"])
    except Exception as e:
        raise HTTPException(503, f"answer failed: {e}")
    return {"query": q, "rewritten": res["rewritten"], "answer": text,
            "sources": res["results"], "ms": round((time.perf_counter() - t0) * 1000, 1)}
