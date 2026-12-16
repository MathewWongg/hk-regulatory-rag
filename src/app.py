"""
Streamlit chat UI for the HK Regulatory RAG assistant.

Run from the project root (venv activated):
    streamlit run src/app.py
"""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.config import EMBED_MODEL, LLM_MODEL, RERANKER_TOP_K, SIMILARITY_TOP_K
from src.query import answer_user_message, get_query_engine

st.set_page_config(
    page_title="HK Regulatory RAG",
    page_icon=":material/gavel:",
    layout="centered",
)

SUGGESTIONS = {
    ":material/water_drop: Liquidity coverage ratio": (
        "What is the Liquidity Coverage Ratio expectation?"
    ),
    ":material/account_balance: Liquidity governance": (
        "Who approves the liquidity risk management strategy?"
    ),
    ":material/description: Reporting expectations": (
        "What reporting expectations apply to liquidity positions?"
    ),
}


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


@st.cache_resource(show_spinner="Loading vector store and models...")
def load_engine():
    return get_query_engine()


def _clear_chat() -> None:
    st.session_state.messages = []


def _render_message(message: dict) -> None:
    role = message["role"]
    avatar = ":material/person:" if role == "user" else ":material/smart_toy:"
    with st.chat_message(role, avatar=avatar):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources", expanded=False):
                st.text(message["sources"])
        if role == "assistant" and message.get("id"):
            st.feedback(
                "thumbs",
                key=f"feedback_{message['id']}",
                persist_state="session",
            )


_init_state()

with st.sidebar:
    st.markdown("### HK Regulatory RAG")
    st.caption(
        "Local assistant for Hong Kong banking documents. "
        "Answers use indexed files in `data/raw/` — not legal advice."
    )
    st.divider()
    st.caption("Models")
    st.markdown(
        f"- LLM: `{LLM_MODEL}`\n"
        f"- Embeddings: `{EMBED_MODEL}`\n"
        f"- Retrieve: `{SIMILARITY_TOP_K}` → rerank `{RERANKER_TOP_K}`"
    )
    st.divider()
    st.button(
        "New chat",
        icon=":material/edit_square:",
        width="stretch",
        on_click=_clear_chat,
        key="new_chat",
    )

st.title("Ask about your documents")
st.caption("Answers stay grounded in your indexed HKMA / Banking Ordinance files.")

try:
    query_engine = load_engine()
except RuntimeError as exc:
    st.error(str(exc), title="Vector store not ready")
    st.info("Run `python -m src.ingest`, then refresh this page.")
    st.stop()

history = st.session_state.messages

for message in history:
    _render_message(message)

prompt = st.chat_input(
    "Ask about your regulatory documents...",
    submit_mode="disable",
)

if not history:
    suggestions = st.empty()
    selected = suggestions.pills(
        "Try asking:",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="start_suggestions",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions.empty()

if prompt:
    history.append(
        {"id": _new_id(), "role": "user", "content": prompt}
    )
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        started = time.perf_counter()
        answer = ""
        sources = ""
        with st.status(":shimmer[Working]", type="compact") as status:
            with st.status("Splitting into questions", type="step"):
                st.caption(
                    "Multi-question prompts are decomposed so each part "
                    "is retrieved separately."
                )
            try:
                with st.status("Retrieving, reranking, and answering", type="step"):
                    st.caption(
                        f"Chroma top {SIMILARITY_TOP_K}, then cross-encoder top "
                        f"{RERANKER_TOP_K}, per question."
                    )
                    answer, sources, questions = answer_user_message(
                        prompt, query_engine
                    )
                    if len(questions) > 1:
                        st.caption(f"Answered {len(questions)} questions.")
                elapsed = max(1, int(round(time.perf_counter() - started)))
                status.update(
                    label=f"Thought for {elapsed} second{'s' if elapsed != 1 else ''}",
                    state="complete",
                )
            except Exception as exc:
                status.update(label="Request failed", state="error")
                answer = (
                    f"Error during query: {type(exc).__name__}: {exc}\n\n"
                    "If this is an MPS / out-of-memory error, restart Streamlit "
                    "so the reranker reloads on CPU. For Ollama timeouts, try: "
                    f'ollama run {LLM_MODEL} "hello"'
                )
                sources = ""

        st.markdown(answer)
        if sources:
            with st.expander("Sources", expanded=True):
                st.text(sources)

        msg_id = _new_id()
        st.feedback(
            "thumbs",
            key=f"feedback_{msg_id}",
            persist_state="session",
        )

    history.append(
        {
            "id": msg_id,
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )
    st.rerun()
