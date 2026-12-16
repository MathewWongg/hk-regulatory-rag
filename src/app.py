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
from src.query import answer_questions, decompose_query, get_query_engine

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


_COPY_BUTTON = st.components.v2.component(
    "hk_rag_copy_button",
    html="""\
<button id="copy" type="button">
  <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" focusable="false">
    <path fill="currentColor" d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z"/>
  </svg>
  <span id="label" aria-live="polite">Copy</span>
</button>
""",
    css="""\
:host { display: inline-block; }
button {
  display: inline-flex;
  align-items: center;
  gap: 0.375rem;
  padding: 0.25rem 0.5rem;
  border: 1px solid transparent;
  border-radius: var(--st-button-radius, 0.5rem);
  background: transparent;
  color: var(--st-text-color, inherit);
  font-family: var(--st-font, inherit);
  font-size: 0.875rem;
  line-height: 1.4;
  cursor: pointer;
}
button:hover {
  background: var(--st-secondary-background-color, transparent);
  color: var(--st-primary-color, inherit);
}
button:focus-visible {
  outline: 2px solid var(--st-primary-color, currentColor);
  outline-offset: 2px;
}
button.copied {
  color: var(--st-primary-color, inherit);
}
""",
    js="""\
export default function (component) {
  const { data, parentElement } = component
  const btn = parentElement.querySelector("#copy")
  const label = parentElement.querySelector("#label")
  if (!btn || !label) return
  let timer = null

  btn.onclick = async () => {
    const text = (data && data.text) || ""
    try {
      await navigator.clipboard.writeText(text)
    } catch (err) {
      const ta = document.createElement("textarea")
      ta.value = text
      ta.setAttribute("readonly", "")
      ta.style.position = "fixed"
      ta.style.opacity = "0"
      document.body.appendChild(ta)
      ta.select()
      try { document.execCommand("copy") } finally { ta.remove() }
    }
    label.textContent = "Copied"
    btn.classList.add("copied")
    if (timer) clearTimeout(timer)
    timer = setTimeout(() => {
      label.textContent = "Copy"
      btn.classList.remove("copied")
    }, 2000)
  }

  return () => {
    if (timer) clearTimeout(timer)
  }
}
""",
)


def _copy_button(text: str, *, key: str) -> None:
    """Render a button that copies an answer to the clipboard."""
    _COPY_BUTTON(key=key, data={"text": text})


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


def _render_step_details(details: list[dict]) -> None:
    """Render the saved details of one thinking step."""
    for detail in details:
        if detail["kind"] == "markdown":
            st.markdown(detail["text"])
        else:
            st.caption(detail["text"])


def _render_thought(thought: dict) -> None:
    """Replay completed thinking steps from chat history, collapsed."""
    seconds = thought.get("seconds")
    if thought.get("failed") or seconds is None:
        label = "Request failed"
        state = "error"
    else:
        label = f"Thought for {seconds} second{'s' if seconds != 1 else ''}"
        state = "complete"
    with st.status(label, type="compact", state=state):
        for step in thought.get("steps", []):
            with st.status(step["label"], type="step", state="complete"):
                _render_step_details(step.get("details", []))


def _render_message(message: dict) -> None:
    role = message["role"]
    avatar = ":material/person:" if role == "user" else ":material/smart_toy:"
    with st.chat_message(role, avatar=avatar):
        if role == "assistant" and message.get("thought"):
            _render_thought(message["thought"])
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources", expanded=False):
                st.text(message["sources"])
        if role == "assistant" and message.get("id"):
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.feedback(
                    "thumbs",
                    key=f"feedback_{message['id']}",
                    persist_state="session",
                )
                _copy_button(
                    message["content"],
                    key=f"copy_{message['id']}",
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
        steps: list[dict] = []
        elapsed: int | None = None
        failed = False
        with st.status(":shimmer[Working]", type="compact") as status:
            try:
                split_started = time.perf_counter()
                split_details: list[dict] = []
                with st.status("Splitting into questions", type="step") as split_step:
                    questions = decompose_query(prompt)
                    if len(questions) > 1:
                        caption = (
                            f"Multi-question prompts are split so each part "
                            f"is retrieved separately. Detected {len(questions)} "
                            f"questions:"
                        )
                        st.caption(caption)
                        split_details.append({"kind": "caption", "text": caption})
                        question_list = "\n".join(
                            f"{i}. {q}"
                            for i, q in enumerate(questions, start=1)
                        )
                        st.markdown(question_list)
                        split_details.append(
                            {"kind": "markdown", "text": question_list}
                        )
                    elif questions:
                        caption = (
                            "Multi-question prompts are decomposed so each part "
                            "is retrieved separately."
                        )
                        single = f"Single question: {questions[0]}"
                        st.caption(caption)
                        st.caption(single)
                        split_details.append({"kind": "caption", "text": caption})
                        split_details.append({"kind": "caption", "text": single})
                    else:
                        caption = "No question detected."
                        st.caption(caption)
                        split_details.append({"kind": "caption", "text": caption})
                split_seconds = time.perf_counter() - split_started
                split_label = f"Splitting into questions ({split_seconds:.1f}s)"
                split_step.update(label=split_label, state="complete")
                steps.append({"label": split_label, "details": split_details})

                answer_started = time.perf_counter()
                answer_caption = (
                    f"Chroma top {SIMILARITY_TOP_K}, then cross-encoder top "
                    f"{RERANKER_TOP_K}, per question."
                )
                with st.status(
                    "Retrieving, reranking, and answering", type="step"
                ) as answer_step:
                    st.caption(answer_caption)
                    answer, sources, timings = answer_questions(
                        questions, query_engine
                    )
                    timing_lines = [
                        f"Retrieving: {timings['retrieving']:.1f}s "
                        f"(Chroma top {SIMILARITY_TOP_K})",
                        f"Reranking: {timings['reranking']:.1f}s "
                        f"(cross-encoder top {RERANKER_TOP_K})",
                        f"Answering: {timings['answering']:.1f}s "
                        f"({LLM_MODEL})",
                    ]
                    for line in timing_lines:
                        st.caption(line)
                answer_seconds = time.perf_counter() - answer_started
                answer_label = (
                    "Retrieving, reranking, and answering "
                    f"({answer_seconds:.1f}s)"
                )
                answer_step.update(label=answer_label, state="complete")
                answer_details = [{"kind": "caption", "text": answer_caption}]
                answer_details.extend(
                    {"kind": "caption", "text": line} for line in timing_lines
                )
                steps.append({"label": answer_label, "details": answer_details})

                elapsed = max(1, int(round(time.perf_counter() - started)))
                status.update(
                    label=f"Thought for {elapsed} second{'s' if elapsed != 1 else ''}",
                    state="complete",
                )
            except Exception as exc:
                failed = True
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
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.feedback(
                "thumbs",
                key=f"feedback_{msg_id}",
                persist_state="session",
            )
            if answer:
                _copy_button(answer, key=f"copy_{msg_id}")

    history.append(
        {
            "id": msg_id,
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "thought": {
                "seconds": elapsed,
                "failed": failed,
                "steps": steps,
            },
        }
    )
    st.rerun()
