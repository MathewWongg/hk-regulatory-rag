"""
Ingest documents from data/raw/ into a local Chroma vector store.

Flow:
  1. Load .txt / .md files
  2. Split into overlapping chunks
  3. Embed each chunk with Ollama (nomic-embed-text)
  4. Save vectors under vectorstore/

Run from the project root (venv activated):
    python -m src.ingest
"""

from __future__ import annotations

import sys

import chromadb
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    EMBED_MODEL,
    OLLAMA_BASE_URL,
    VECTORSTORE_DIR,
)


def configure_embedding() -> None:
    """Tell LlamaIndex to use the local Ollama embedding model."""
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


def load_documents():
    """Read every .txt / .md file in data/raw/."""
    if not DATA_DIR.exists():
        print(f"ERROR: data folder not found: {DATA_DIR}")
        sys.exit(1)

    reader = SimpleDirectoryReader(
        input_dir=str(DATA_DIR),
        required_exts=[".txt", ".md"],
        recursive=False,
    )
    documents = reader.load_data()

    if not documents:
        print(f"ERROR: no .txt or .md files found in {DATA_DIR}")
        sys.exit(1)

    print(f"Loaded {len(documents)} document(s) from {DATA_DIR}")
    return documents


def build_vector_store() -> ChromaVectorStore:
    """
    Open Chroma on disk and create a fresh collection.

    Deleting the old collection avoids duplicate chunks when you re-run ingest.
    """
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))

    existing = {c.name for c in client.list_collections()}
    if COLLECTION_NAME in existing:
        print(f"Removing old collection '{COLLECTION_NAME}'...")
        client.delete_collection(COLLECTION_NAME)

    collection = client.get_or_create_collection(COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


def main() -> None:
    print("Configuring embedding model...")
    configure_embedding()

    print("Loading documents...")
    documents = load_documents()

    print("Preparing Chroma vector store...")
    vector_store = build_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    print("Embedding and indexing (may take a minute)...")
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[splitter],
        show_progress=True,
    )

    print("Done.")
    print(f"Saved to: {VECTORSTORE_DIR}")
    print(f"Collection: {COLLECTION_NAME}")
    print("Next step: we will write src/query.py")


if __name__ == "__main__":
    main()
