"""
Central settings for the HK Regulatory RAG project.

Change model names, folder paths, and chunk sizes here.
ingest.py and query.py will import from this file later.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders (works on both Mac and Windows)
# ---------------------------------------------------------------------------
# Path(__file__) = this file: src/config.py
# .parent = src/
# .parent.parent = project root (hk-regulatory-rag/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
# These names must match what you pulled with: ollama pull <name>
LLM_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# Chroma collection name
# ---------------------------------------------------------------------------
COLLECTION_NAME = "hk_regulatory"

# ---------------------------------------------------------------------------
# Chunking & retrieval (used in later steps)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
SIMILARITY_TOP_K = 3
