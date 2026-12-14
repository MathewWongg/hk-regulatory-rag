# HK Regulatory RAG

A **private, local** Retrieval-Augmented Generation (RAG) assistant for Hong Kong banking regulatory documents (HKMA circulars / Supervisory Policy Manual style material, and Banking Ordinance content).

Ask a question in the **terminal** or **Streamlit chat UI** → the app retrieves relevant document chunks → a local LLM answers **with source citations** (filename + page for PDFs).

Nothing is sent to cloud LLM APIs. Models run on your machine via [Ollama](https://ollama.com).

> **Note:** The sample file in `data/raw/` is a **fictional training excerpt**, not official HKMA text. Add your own PDFs locally for real use. This tool does not give legal advice.

---

## Stack

| Layer | Tool | Role |
|-------|------|------|
| Language | Python 3.10+ | Application code |
| LLM | Ollama + `llama3.2` | Writes answers |
| Embeddings | Ollama + `nomic-embed-text` | Turns text into vectors for search |
| Orchestration | LlamaIndex | Load → chunk → index → query |
| Vector store | Chroma (local disk) | Stores embeddings under `vectorstore/` |
| PDF parsing | PyMuPDF | Extracts text from PDFs (one page → one document unit) |
| UI | Streamlit | Browser chat (`src/app.py`) |

---

## Project layout

```text
hk-regulatory-rag/
├── data/raw/                 # Source docs: .txt / .md / .pdf
│   └── sample_hkma_liquidity.txt   # tracked sample (real PDFs stay local)
├── vectorstore/              # Chroma DB (gitignored; created by ingest)
├── src/
│   ├── __init__.py           # Marks src as a Python package
│   ├── config.py             # Paths, model names, chunk settings
│   ├── ingest.py             # Load docs → embed → save to Chroma
│   ├── query.py              # CLI Q&A + shared query helpers
│   └── app.py                # Streamlit chat UI
├── requirements.txt
├── .gitignore
├── .env                      # Optional local secrets (not committed)
└── README.md
```

---

## How it works

1. **Ingest** — read files from `data/raw/` → split into overlapping chunks → embed with `nomic-embed-text` → store vectors in Chroma (`vectorstore/`).
   - `.txt` / `.md`: loaded as whole files, then chunked
   - `.pdf`: each page is extracted with PyMuPDF, then chunked (page number kept in metadata)
2. **Query** — embed your question → find the most similar chunks → send those chunks + the question to `llama3.2` → show the answer and source snippets (terminal or Streamlit).

You do **not** run `config.py` by itself. `ingest.py`, `query.py`, and `app.py` import settings / helpers from the shared modules.

---

## Setup

### Prerequisites

- Python 3.10 or newer
- [Ollama](https://ollama.com) installed and running

### 1. Pull Ollama models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Check they are installed:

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

You should see `(.venv)` in your terminal prompt when the environment is active.

### 3. Add documents

Place files in `data/raw/`:

| Type | Extension | Notes |
|------|-----------|--------|
| Text | `.txt`, `.md` | Simple; good for samples |
| PDF | `.pdf` | Text-based PDFs work; scanned image-only PDFs need OCR (not supported yet) |

A sample text file is included:

- `data/raw/sample_hkma_liquidity.txt`

Real regulatory PDFs are **ignored by Git** (see [Git notes](#git-notes)). Keep them on your machine only, then ingest locally.

---

## Usage

Always run commands from the **project root**, with the venv activated and Ollama running.

### Index documents

```bash
python -m src.ingest
```

Re-run this whenever you add, edit, or remove files in `data/raw/`. Each run rebuilds the Chroma collection so you do not get duplicate chunks.

### Ask questions (terminal)

```bash
python -m src.query
```

Type `quit`, `exit`, or `q` to stop.

### Ask questions (Streamlit UI)

```bash
streamlit run src/app.py
```

Your browser opens a chat page. Sources appear in an expander under each answer.

Stop the server with **Ctrl + C** in the terminal.

Example questions:

- What is the Liquidity Coverage Ratio expectation?
- Who approves the liquidity risk management strategy?

Citations look like:

```text
[1] some_circular.pdf, page 3  (score=0.812)
    ...snippet...
```

**First answer can be slow** on a MacBook Air while `llama3.2` loads into memory. If it times out, warm up the model first:

```bash
ollama run llama3.2 "hello"
```

Then ask again in the terminal or Streamlit.

---

## Configuration

Edit `src/config.py` to change:

| Setting | Meaning |
|---------|---------|
| `DATA_DIR` | Where source documents live |
| `VECTORSTORE_DIR` | Where Chroma saves data |
| `LLM_MODEL` / `EMBED_MODEL` | Ollama model names |
| `OLLAMA_BASE_URL` | Default `http://localhost:11434` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | How text is split (`SentenceSplitter`, sizes in characters) |
| `SIMILARITY_TOP_K` | How many chunks are retrieved per question |

---

## Troubleshooting

| Problem | What to try |
|---------|-------------|
| `ModuleNotFoundError` (packages) | Activate `.venv`, then `pip install -r requirements.txt` |
| `No module named 'src'` | Run from the **project root**. `app.py` also adds the project root to `sys.path` for Streamlit |
| `collection not found` / empty store | Run `python -m src.ingest` first, then refresh Streamlit |
| `httpx.ReadTimeout` | Wait longer, or run `ollama run llama3.2 "hello"` to warm up |
| `pull model manifest: file does not exist` | Check the model name spelling (`llama3.2`, not `llam3.2`) |
| Ollama connection errors | Confirm Ollama is running: `curl http://localhost:11434/api/tags` |
| PDF ingests but answers miss content | PDF may be scanned (images only). PyMuPDF only extracts selectable text |
| PDF not picked up | Must end with `.pdf` and sit directly in `data/raw/` (not a subfolder) |
| Streamlit terminal “stuck” | Normal while the server runs — stop with **Ctrl + C** |

---

## Git notes

**Do commit:** source code, `requirements.txt`, `.gitignore`, README, and `sample_*.txt` files under `data/raw/`.

**Do not commit:**

- `.venv/`
- `.env` (secrets)
- `vectorstore/` contents (regenerated by ingest)
- Real source docs in `data/raw/` (PDFs, etc.) — ignored so the repo stays small and you avoid redistributing official documents

`.gitignore` keeps the folder and samples like this:

```gitignore
data/raw/*
!data/raw/.gitkeep
!data/raw/sample_*.txt
```

After cloning: put your own PDFs into `data/raw/`, then run ingest.

---

## Roadmap

- [x] Project scaffold
- [x] Minimal text RAG pipeline (ingest + query + citations)
- [x] PDF ingest with PyMuPDF + page in citations
- [x] Streamlit chat UI
- [ ] Richer citation metadata (document title, section, date)
- [ ] Simple evaluation set (fixed questions + expected sources)
- [ ] OCR for scanned PDFs (optional)

---

## License / disclaimer

For personal learning and internal experimentation. Always verify answers against official HKMA / Ordinance publications before relying on them for compliance or legal decisions.
