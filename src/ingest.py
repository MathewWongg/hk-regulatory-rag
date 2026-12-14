"""
Ingest documents from data/raw/ into a local Chroma vector store.

Supports:
  - .txt / .md  (plain text)
  - .pdf        (extracted with PyMuPDF, one LlamaIndex Document per page)

Flow:
  1. Load files from data/raw/
  2. Split into overlapping chunks
  3. Embed each chunk with Ollama (nomic-embed-text)
  4. Save vectors under vectorstore/

Run from the project root (venv activated):
    python -m src.ingest
"""

from __future__ import annotations

import sys

import chromadb
import pymupdf
from llama_index.core import (
    Document,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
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


def load_text_documents() -> list[Document]:
    """Read .txt / .md files with LlamaIndex's folder reader."""
    paths = list(DATA_DIR.glob("*.txt")) + list(DATA_DIR.glob("*.md"))
    if not paths:
        return []

    reader = SimpleDirectoryReader(
        input_dir=str(DATA_DIR),
        required_exts=[".txt", ".md"],
        recursive=False,
    )
    return reader.load_data()


def load_pdf_documents() -> list[Document]:
    """
    Read PDFs with PyMuPDF.

    Each page becomes one Document so citations can show file + page number.
    Empty pages are skipped.
    """
    documents: list[Document] = []

    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        page_count = doc.page_count
        pages_kept = 0
        try:
            for page_index, page in enumerate(doc):
                text = page.get_text("text").strip()
                if not text:
                    continue

                # page_index is 0-based; store 1-based page for humans
                page_number = page_index + 1
                documents.append(
                    Document(
                        text=text,
                        metadata={
                            "file_name": pdf_path.name,
                            "file_path": str(pdf_path),
                            "page_label": str(page_number),
                            "page": page_number,
                            "file_type": "pdf",
                        },
                    )
                )
                pages_kept += 1
        finally:
            doc.close()

        print(f"  PDF: {pdf_path.name} ({page_count} pages, {pages_kept} with text)")

    return documents


def load_documents() -> list[Document]:
    """Load all supported files under data/raw/."""
    if not DATA_DIR.exists():
        print(f"ERROR: data folder not found: {DATA_DIR}")
        sys.exit(1)

    text_docs = load_text_documents()
    pdf_docs = load_pdf_documents()
    documents = text_docs + pdf_docs

    if not documents:
        print(f"ERROR: no .txt, .md, or .pdf files found in {DATA_DIR}")
        sys.exit(1)

    print(
        f"Loaded {len(documents)} document unit(s) "
        f"({len(text_docs)} text file(s), {len(pdf_docs)} PDF page(s)) "
        f"from {DATA_DIR}"
    )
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
    print("Next: python -m src.query")


if __name__ == "__main__":
    main()
