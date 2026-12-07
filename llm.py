"""Part 2 - Everything that talks to the local Ollama server (port 11434)."""
import re

import requests

from config import EMBED_MODEL, LLM_MODEL, LLM_TEMPERATURE, OLLAMA_URL

REWRITE_PROMPT = """Rewrite this search query for an academic digital library.
Keep its meaning, use technical terms and add 2-3 synonyms.
Return one line only, with no explanation.

Query: {query}
Rewritten query:"""

RAG_PROMPT = """You are the assistant of an academic digital library.
Answer the question in 4-5 sentences using ONLY the sources below.
Cite the sources as [n]. If the sources do not answer the question, say so.

Sources:
{sources}

Question: {query}
Answer:"""


def embed(texts, model=EMBED_MODEL):
    """Return one vector per text (Ollama /api/embed)."""
    r = requests.post(f"{OLLAMA_URL}/api/embed",
                      json={"model": model, "input": list(texts)}, timeout=600)
    r.raise_for_status()
    return r.json()["embeddings"]


def generate(prompt, model=LLM_MODEL, temperature=LLM_TEMPERATURE):
    r = requests.post(f"{OLLAMA_URL}/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False,
                            "options": {"temperature": temperature}},
                      timeout=600)
    r.raise_for_status()
    return r.json()["response"].strip()


def rewrite_query(query):
    out = generate(REWRITE_PROMPT.format(query=query))
    line = next((l for l in out.splitlines() if l.strip()), query)
    return line.strip().strip('"').strip()


def format_sources(papers):
    return "\n\n".join(
        f"[{i}] {p['title']}\n{p['abstract']}" for i, p in enumerate(papers, 1)
    )


def answer(query, papers):
    """RAG: generate an answer citing [1]..[n] from the retrieved papers."""
    if not papers:
        return "No sources were found for this question."
    return generate(RAG_PROMPT.format(sources=format_sources(papers), query=query))


def cited_numbers(text):
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
