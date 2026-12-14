"""
Streamlit chat UI for the HK Regulatory RAG assistant.

Prerequisites:
  1. pip install -r requirements.txt  (includes streamlit)
  2. Ollama running with llama3.2 + nomic-embed-text
  3. python -m src.ingest already run

Run from the project root (venv activated):
    streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# streamlit run src/app.py does not always put the project root on sys.path,
# so "import src..." can fail. python -m src.query works because -m adds the root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.query import format_citations, get_query_engine


st.set_page_config(
    page_title="HK Regulatory RAG",
    page_icon="📄",
    layout="centered",
)

st.title("HK Regulatory RAG")
st.caption(
    "Local assistant for HK banking documents. "
    "Answers use your indexed files in data/raw/ — not legal advice."
)


@st.cache_resource(show_spinner="Loading vector store and models...")
def load_engine():
    """
    Load once per Streamlit session and reuse.

    cache_resource keeps the heavy Chroma + Ollama setup from reloading
    on every chat message.
    """
    return get_query_engine()


try:
    query_engine = load_engine()
except RuntimeError as exc:
    st.error(str(exc))
    st.info("After ingest succeeds, refresh this page.")
    st.stop()

# Chat history lives in session_state (survives reruns within one browser tab)
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                st.text(message["sources"])

prompt = st.chat_input("Ask about your regulatory documents...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking (first answer can be slow while Ollama loads)..."):
            try:
                response = query_engine.query(prompt)
                answer = str(response).strip()
                sources = format_citations(response)
            except Exception as exc:
                answer = (
                    f"Error talking to Ollama: {type(exc).__name__}: {exc}\n\n"
                    'Try warming up the model: ollama run llama3.2 "hello"'
                )
                sources = ""

        st.markdown(answer)
        if sources:
            with st.expander("Sources", expanded=True):
                st.text(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
