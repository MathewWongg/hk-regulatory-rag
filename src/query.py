"""
Ask questions against the indexed documents, with source citations.

Prerequisites:
  1. Ollama is running (llama3.2 + nomic-embed-text pulled)
  2. You already ran: python -m src.ingest

Run from the project root (venv activated):
    python -m src.query
"""

from __future__ import annotations

import sys

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import (
    COLLECTION_NAME,
    EMBED_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    SIMILARITY_TOP_K,
    VECTORSTORE_DIR,
)


def configure_models() -> None:
    """Tell LlamaIndex which local LLM and embedding model to use."""
    # MacBook Air (CPU) can take several minutes on the first llama3.2 reply
    # while the model loads into memory — use a long timeout.
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=600.0,
        temperature=0.1,  # low = more focused answers for regulatory Q&A
    )
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


def load_index() -> VectorStoreIndex:
    """Re-open the Chroma collection created by ingest.py (no re-embedding)."""
    if not VECTORSTORE_DIR.exists():
        print(f"ERROR: vector store not found at {VECTORSTORE_DIR}")
        print("Run ingest first: python -m src.ingest")
        sys.exit(1)

    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    existing = {c.name for c in client.list_collections()}

    if COLLECTION_NAME not in existing:
        print(f"ERROR: collection '{COLLECTION_NAME}' not found.")
        print("Run ingest first: python -m src.ingest")
        sys.exit(1)

    collection = client.get_collection(COLLECTION_NAME)
    if collection.count() == 0:
        print("ERROR: collection is empty. Run ingest again.")
        sys.exit(1)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store)


def print_citations(response) -> None:
    """Print which document chunks were used to build the answer."""
    if not response.source_nodes:
        print("\n(No source chunks returned.)")
        return

    print("\n--- Sources ---")
    for i, node in enumerate(response.source_nodes, start=1):
        meta = node.node.metadata or {}
        file_name = meta.get("file_name") or meta.get("filename") or "unknown"
        page = meta.get("page") or meta.get("page_label")
        page_text = f", page {page}" if page not in (None, "") else ""
        score = node.score
        score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"

        snippet = node.node.get_content().strip().replace("\n", " ")
        if len(snippet) > 180:
            snippet = snippet[:180] + "..."

        print(f"[{i}] {file_name}{page_text}  (score={score_text})")
        print(f"    {snippet}")
    print("---------------")


def main() -> None:
    print("Configuring models...")
    configure_models()

    print("Loading vector store...")
    index = load_index()
    query_engine = index.as_query_engine(similarity_top_k=SIMILARITY_TOP_K)

    print("Ready. Ask a question about your documents.")
    print("First answer can be slow while Ollama loads llama3.2 — wait for it.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Bye.")
            break

        print("Thinking ...")
        try:
            response = query_engine.query(question)
        except Exception as exc:
            # Common on slow Macs: httpx.ReadTimeout while Ollama loads the LLM
            print("\nERROR talking to Ollama:", type(exc).__name__, "-", exc)
            print("Try this in another terminal first to warm up the model:")
            print('  ollama run llama3.2 "hello"')
            print("Then ask your question again here.\n")
            continue

        print("\nAnswer:")
        print(str(response).strip())
        print_citations(response)
        print()


if __name__ == "__main__":
    main()
