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
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.prompts import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import (
    COLLECTION_NAME,
    EMBED_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    RERANKER_TOP_K,
    SENTENCE_TRANSFORMERS_MODEL,
    SIMILARITY_TOP_K,
    SYSTEM_PROMPT,
    VECTORSTORE_DIR,
)

TEXT_QA_TEMPLATE = PromptTemplate(
    f"{SYSTEM_PROMPT}\n\n"
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, answer the query.\n"
    "Query: {query_str}\n"
    "Answer: "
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
        raise RuntimeError(
            f"Vector store not found at {VECTORSTORE_DIR}. "
            "Run ingest first: python -m src.ingest"
        )

    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    existing = {c.name for c in client.list_collections()}

    if COLLECTION_NAME not in existing:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' not found. "
            "Run ingest first: python -m src.ingest"
        )

    collection = client.get_collection(COLLECTION_NAME)
    if collection.count() == 0:
        raise RuntimeError("Collection is empty. Run ingest again.")

    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store)


def get_query_engine():
    """
    Configure models and return a ready query engine (CLI + Streamlit).

    Flow:
      1) Chroma vector search → top SIMILARITY_TOP_K (10) chunks
      2) Sentence-Transformers reranker → keep RERANKER_TOP_K (3)
      3) LLM answers using those 3 chunks
    """
    configure_models()
    index = load_index()
    retriever = index.as_retriever(similarity_top_k=SIMILARITY_TOP_K)
    reranker = SentenceTransformerRerank(
        model=SENTENCE_TRANSFORMERS_MODEL,
        top_n=RERANKER_TOP_K,
    )
    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=[reranker],
        text_qa_template=TEXT_QA_TEMPLATE,
    )


def format_citations(response) -> str:
    """Build a plain-text citations block for terminal or Streamlit."""
    nodes = list(response.source_nodes or [])[:RERANKER_TOP_K]
    if not nodes:
        return "(No source chunks returned.)"

    lines = ["--- Sources ---"]
    for i, node in enumerate(nodes, start=1):
        meta = node.node.metadata or {}
        file_name = meta.get("file_name") or meta.get("filename") or "unknown"
        page = meta.get("page") or meta.get("page_label")
        page_text = f", page {page}" if page not in (None, "") else ""
        score = node.score
        score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"

        snippet = node.node.get_content().strip().replace("\n", " ")
        if len(snippet) > 180:
            snippet = snippet[:180] + "..."

        lines.append(f"[{i}] {file_name}{page_text}  (score={score_text})")
        lines.append(f"    {snippet}")
    lines.append("---------------")
    return "\n".join(lines)


def print_citations(response) -> None:
    """Print which document chunks were used to build the answer."""
    print("\n" + format_citations(response))


def main() -> None:
    print("Configuring models...")
    try:
        query_engine = get_query_engine()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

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
