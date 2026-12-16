# HK Regulatory RAG

A **private, local** Retrieval-Augmented Generation (RAG) assistant for Hong Kong banking regulatory documents (HKMA circulars, Supervisory Policy Manual–style material, and Banking Ordinance content).

Ask in the **terminal** or **Streamlit chat UI** → optionally **split multi-question prompts** → retrieve → **rerank** → answer with **source citations** (filename + page for PDFs, plus rag and rerank scores).

All models run on your machine via [Ollama](https://ollama.com). Nothing is sent to cloud LLM APIs.

> **Note:** `data/raw/sample_hkma_liquidity.txt` is a **fictional training excerpt**, not official HKMA text. Add your own PDFs locally for real use. This tool does not give legal advice.

---

## Stack

| Layer | Tool | Role |
|-------|------|------|
| Language | Python 3.10+ | Application code |
| LLM | Ollama + `LLM_MODEL` (default `llama3.2`) | Decomposes multi-question prompts and writes answers |
| Embeddings | Ollama + `nomic-embed-text` | Vectors for search |
| Reranker | Sentence-Transformers `BAAI/bge-reranker-base` (CPU) | Keeps top chunks after retrieval |
| Orchestration | LlamaIndex | Load → chunk → index → query |
| Vector store | Chroma (local disk) | Stored under `vectorstore/` |
| PDF parsing | PyMuPDF | Text from PDFs (one page → one document unit) |
| UI | Streamlit | Browser chat (`src/app.py`) |

---

## Project layout

```text
hk-regulatory-rag/
├── data/raw/                 # Source docs: .txt / .md / .pdf
│   └── sample_hkma_liquidity.txt   # tracked sample (real PDFs stay local)
├── vectorstore/              # Chroma DB (gitignored; created by ingest)
├── src/
│   ├── __init__.py
│   ├── config.py             # Paths, models, chunking, SYSTEM_PROMPT
│   ├── ingest.py             # Load docs → embed → Chroma
│   ├── query.py              # Decompose + CLI Q&A + shared query engine
│   └── app.py                # Streamlit chat UI
├── .streamlit/config.toml    # Streamlit theme
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How it works

1. **Ingest** — read `data/raw/` → chunk → embed with `nomic-embed-text` → save to Chroma.
   - `.txt` / `.md`: whole file, then chunked
   - `.pdf`: each page extracted with PyMuPDF, then chunked (page kept in metadata)
2. **Query**
   - **Decompose** — the configured LLM turns a multi-question message into standalone questions (a single question stays as one item; on failure, the original message is used)
   - **Per question** — retrieve top **10** chunks (`SIMILARITY_TOP_K`) → cross-encoder **rerank** on CPU → keep top **3** (`RERANKER_TOP_K`)
   - **Answer** — the LLM uses those 3 chunks + `SYSTEM_PROMPT`
   - **Combine** — multi-question answers and sources are merged into one response

You do **not** run `config.py` alone. `ingest.py`, `query.py`, and `app.py` import from it.

---

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

### 1. Pull Ollama models

```bash
ollama pull llama3.2          # or whatever you set as LLM_MODEL in src/config.py
ollama pull nomic-embed-text
```

```bash
ollama list
```

### 2. Create a virtual environment and install packages

**Mac / Linux:**

```bash
cd hk-regulatory-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
cd hk-regulatory-rag
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

First query may download the reranker model (`BAAI/bge-reranker-base`) once.

### 3. Add documents

Put files in `data/raw/`:

| Type | Extension | Notes |
|------|-----------|--------|
| Text | `.txt`, `.md` | Good for samples |
| PDF | `.pdf` | Text-based PDFs work; scanned/image-only PDFs need OCR (not supported) |

Included sample: `data/raw/sample_hkma_liquidity.txt`

Real regulatory PDFs are **gitignored** — keep them local only.

---

## Usage

Run from the **project root**, with the venv activated and Ollama running.

### Index documents

```bash
python -m src.ingest
```

Re-run after you add, edit, or remove files in `data/raw/`. Each run rebuilds the Chroma collection.

### Ask questions (terminal)

```bash
python -m src.query
```

Type `quit`, `exit`, or `q` to stop.

### Ask questions (Streamlit UI)

```bash
streamlit run src/app.py
```

Includes suggestion chips, a working status (split → retrieve/rerank/answer), Sources expander, and thumbs feedback. Stop with **Ctrl + C**.

Example questions:

- What is the Liquidity Coverage Ratio expectation?
- Who approves the liquidity risk management strategy?
- What is the LCR expectation, and who approves the liquidity risk management strategy?

Citations show both scores:

```text
--- Sources ---
[1] some_circular.pdf, page 3  (rag=0.812, rerank=1.245)
    ...snippet...
```

- `rag` — Chroma retrieval similarity
- `rerank` — cross-encoder score used to pick the final top chunks

**First answer can be slow** while the LLM (and the first-time reranker) load. Warm up if needed (use your `LLM_MODEL` name):

```bash
ollama run llama3.2 "hello"
```

---

## Configuration

Edit `src/config.py`:

| Setting | Meaning |
|---------|---------|
| `LLM_MODEL` / `EMBED_MODEL` | Ollama model names |
| `OLLAMA_BASE_URL` | Default `http://localhost:11434` |
| `SIMILARITY_TOP_K` | Chroma candidates (default `10`) |
| `RERANKER_TOP_K` | Chunks kept after rerank (default `3`) |
| `SENTENCE_TRANSFORMERS_MODEL` | Cross-encoder model id |
| `RERANKER_DEVICE` | Reranker device (default `cpu`; avoids MPS OOM next to Ollama) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Character-based chunking |
| `SYSTEM_PROMPT` | Grounding rules for the LLM |

Changing chunk settings or documents requires **re-ingest**. Changing `SYSTEM_PROMPT`, decomposition, or rerank settings only needs a query/Streamlit restart.

---

## Roadmap

- [x] Project scaffold
- [x] Text RAG pipeline (ingest + query + citations)
- [x] PDF ingest with PyMuPDF + page citations
- [x] Cross-encoder rerank + grounded `SYSTEM_PROMPT`
- [x] Streamlit chat UI
- [x] Query decomposition for multi-question prompts
- [x] Separate rag / rerank scores in citations
- [ ] Richer citation metadata (title, section, date)
- [ ] Evaluation set (fixed questions + expected sources)
- [ ] OCR for scanned PDFs (optional)

---

## License / disclaimer

For personal learning and internal experimentation. Always verify answers against official HKMA / Ordinance publications before relying on them for compliance or legal decisions.
