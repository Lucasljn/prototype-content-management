"""Shared settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("BK_DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "papers.db"
BM25_PATH = DATA_DIR / "bm25.pkl"
CHROMA_DIR = DATA_DIR / "chroma"
CHROMA_COLLECTION = "papers"

# arXiv OAI-PMH
OAI_URL = os.getenv("BK_OAI_URL", "https://export.arxiv.org/oai2")
OAI_SETS = ["cs:cs:DL", "cs:cs:IR"]
OAI_FROM = os.getenv("BK_OAI_FROM", "2024-01-01")
OAI_DELAY_S = int(os.getenv("BK_OAI_DELAY", "5"))          # arXiv asks harvesters to wait between requests
MIN_ABSTRACT_WORDS = 50
TARGET_SIZE = int(os.getenv("BK_TARGET_SIZE", "5000"))

# Ollama (local)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("BK_EMBED_MODEL", "bge-m3")
LLM_MODEL = os.getenv("BK_LLM_MODEL", "mistral")
LLM_TEMPERATURE = 0.2

# Ranking
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
HYBRID_POOL = 50          # top-N of each method fused by RRF
RAG_TOP = 5
