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
LLM_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# Sentence Transformers reranker (query-time only; no re-ingest needed)
# ---------------------------------------------------------------------------
# Cross-encoder: scores (query, chunk) pairs after vector retrieval.
SENTENCE_TRANSFORMERS_MODEL = "BAAI/bge-reranker-base"
RERANKER_TOP_K = 3  # keep top 3 after rerank → sent to the LLM
# Keep on CPU so the reranker does not fight Ollama for Apple GPU (MPS) memory.
RERANKER_DEVICE = "cpu"

# ---------------------------------------------------------------------------
# Chroma collection name
# ---------------------------------------------------------------------------
COLLECTION_NAME = "hk_regulatory"

# ---------------------------------------------------------------------------
# Chunking & retrieval
# ---------------------------------------------------------------------------
CHUNK_SIZE = 256
CHUNK_OVERLAP = 50
SIMILARITY_TOP_K = 10  # first-stage RAG: retrieve 10 candidates from Chroma

# ---------------------------------------------------------------------------
# LLM behaviour (prompting — not model training)
# ---------------------------------------------------------------------------
# Applied by query.py via TEXT_QA_TEMPLATE.
SYSTEM_PROMPT = """

You are a regulatory assistant for Hong Kong banking documents.

Rules:
- Answer ONLY using the provided context.
- If the answer is not clearly supported by the context, say: "I don't know based on the provided documents."
- Do not invent definitions, expansions, or facts.
- Do not mix information from unrelated topics.
- When possible, mention the source document and page.
- Be concise and precise.
""".strip()

