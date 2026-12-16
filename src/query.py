"""
Ask questions against the indexed documents, with source citations.

Prerequisites:
  1. Ollama is running (LLM_MODEL + nomic-embed-text pulled)
  2. You already ran: python -m src.ingest

Run from the project root (venv activated):
    python -m src.query
"""

from __future__ import annotations

import ast
import json
import re
import sys
import time
from collections.abc import Iterator

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.prompts import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import QueryBundle
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import (
    COLLECTION_NAME,
    EMBED_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    RERANKER_DEVICE,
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

# Multi-question prompts are split before retrieve/rerank so each intent
# gets its own embedding instead of one blended vector.
DECOMPOSE_PROMPT = """You split user messages into standalone questions for a document Q&A system.

Rules:
- If the message has multiple distinct questions, return one string per question.
- If it has only one question or request, return a list with that single item.
- Rewrite each item as a clear, self-contained question.
- Do not answer the questions.
- Do not add questions the user did not ask.
- Return ONLY a JSON array of strings. No markdown fences, no commentary.

User message:
\"\"\"{user_message}\"\"\"

JSON array:"""


def configure_models() -> None:
    """Tell LlamaIndex which local LLM and embedding model to use."""
    # MacBook Air (CPU) can take several minutes on the first LLM reply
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
        device=RERANKER_DEVICE,
        # Preserve Chroma similarity before it is overwritten by the rerank score.
        keep_retrieval_score=True,
    )
    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=[reranker],
        text_qa_template=TEXT_QA_TEMPLATE,
    )


def _parse_question_list(raw: str) -> list[str]:
    """Parse a model response into a list of question strings."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|python)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    for parser in (json.loads, ast.literal_eval):
        try:
            data = parser(text)
        except (json.JSONDecodeError, SyntaxError, ValueError):
            continue
        if isinstance(data, str) and data.strip():
            return [data.strip()]
        if isinstance(data, list):
            questions = [str(item).strip() for item in data if str(item).strip()]
            if questions:
                return questions

    match = re.search(r"\[[\s\S]*\]", text)
    if match and match.group(0) != text:
        return _parse_question_list(match.group(0))

    return []


def decompose_query(user_message: str) -> list[str]:
    """
    Use the local LLM to turn one user message into standalone questions.

    Why: embedding the whole multi-question prompt once blends unrelated
    intents and hurts retrieval/rerank. Split first, then retrieve per question.
    On any failure, fall back to the original message as a single question.
    """
    text = user_message.strip()
    if not text:
        return []

    llm = Settings.llm
    if llm is None:
        return [text]

    prompt = DECOMPOSE_PROMPT.format(user_message=text)
    try:
        raw = str(llm.complete(prompt)).strip()
        questions = _parse_question_list(raw)
        if not questions:
            return [text]
        return questions
    except Exception:
        return [text]


def _format_score(value) -> str:
    """Format a score for display; handle NumPy scalars from the reranker."""
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"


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

        # retrieval_score = Chroma similarity; node.score = cross-encoder rerank.
        rag_score = _format_score(meta.get("retrieval_score"))
        rerank_score = _format_score(node.score)

        snippet = node.node.get_content().strip().replace("\n", " ")
        if len(snippet) > 180:
            snippet = snippet[:180] + "..."

        lines.append(
            f"[{i}] {file_name}{page_text}  "
            f"(rag={rag_score}, rerank={rerank_score})"
        )
        lines.append(f"    {snippet}")
    lines.append("---------------")
    return "\n".join(lines)


def iter_answer_questions(questions: list[str], query_engine) -> Iterator[tuple]:
    """
    Answer questions while yielding phase events for live UI progress.

    Phases run one at a time across all questions: retrieve every question,
    then rerank every question, then synthesize every answer. Yields:
      ("start", phase)          phase in retrieving | reranking | answering
      ("end", phase, seconds)   total seconds for that phase
      ("result", (answer, sources, timings))

    Uses query_engine's public retriever plus its internal postprocessor and
    synthesizer so behavior stays identical to query_engine.query() while
    each phase can be timed and shown separately.
    """
    totals = {"retrieving": 0.0, "reranking": 0.0, "answering": 0.0}
    if not questions:
        yield ("result", ("", "(No source chunks returned.)", totals))
        return

    query_bundles = [QueryBundle(query_str=q) for q in questions]

    yield ("start", "retrieving")
    started = time.perf_counter()
    nodes_by_question = [
        query_engine.retriever.retrieve(query_bundle)
        for query_bundle in query_bundles
    ]
    totals["retrieving"] = time.perf_counter() - started
    yield ("end", "retrieving", totals["retrieving"])

    yield ("start", "reranking")
    started = time.perf_counter()
    reranked_nodes = [
        query_engine._apply_node_postprocessors(
            nodes, query_bundle=query_bundle
        )
        for nodes, query_bundle in zip(nodes_by_question, query_bundles)
    ]
    totals["reranking"] = time.perf_counter() - started
    yield ("end", "reranking", totals["reranking"])

    yield ("start", "answering")
    started = time.perf_counter()
    responses = [
        query_engine._response_synthesizer.synthesize(
            query=query_bundle, nodes=nodes
        )
        for query_bundle, nodes in zip(query_bundles, reranked_nodes)
    ]
    totals["answering"] = time.perf_counter() - started
    yield ("end", "answering", totals["answering"])

    answers: list[str] = []
    source_blocks: list[str] = []
    for index, (question, response) in enumerate(
        zip(questions, responses), start=1
    ):
        answer = str(response).strip()
        citations = format_citations(response)
        if len(questions) == 1:
            answers.append(answer)
            source_blocks.append(citations)
        else:
            answers.append(f"### {index}. {question}\n\n{answer}")
            source_blocks.append(f"### {index}. {question}\n{citations}")

    yield (
        "result",
        ("\n\n".join(answers), "\n\n".join(source_blocks), totals),
    )


def answer_questions(
    questions: list[str], query_engine
) -> tuple[str, str, dict[str, float]]:
    """
    Run retrieve → rerank → generate for each question, then combine.

    Returns (combined_answer, combined_sources, timings) where timings holds
    total seconds spent in "retrieving", "reranking", and "answering".
    """
    result: tuple[str, str, dict[str, float]] | None = None
    for event in iter_answer_questions(questions, query_engine):
        if event[0] == "result":
            result = event[1]
    if result is None:
        return "", "(No source chunks returned.)", {
            "retrieving": 0.0,
            "reranking": 0.0,
            "answering": 0.0,
        }
    return result


def answer_user_message(user_message: str, query_engine) -> tuple[str, str, list[str]]:
    """
    Decompose → retrieve/rerank/generate per question → combine.

    Returns (combined_answer, combined_sources, questions).
    """
    questions = decompose_query(user_message)
    answer, sources, _ = answer_questions(questions, query_engine)
    return answer, sources, questions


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
    print("Multi-question prompts are split, then answered one by one.")
    print(f"First answer can be slow while Ollama loads {LLM_MODEL} — wait for it.")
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
            print("Decomposing prompt into standalone question(s)...")
            questions = decompose_query(question)
            if not questions:
                print("No question detected.\n")
                continue
            if len(questions) > 1:
                print(f"Split into {len(questions)} questions:")
                for i, q in enumerate(questions, start=1):
                    print(f"  {i}. {q}")
            else:
                print(f"Single question: {questions[0]}")

            print(f"Retrieving and answering {len(questions)} question(s)...")
            answer, sources, _ = answer_questions(questions, query_engine)
        except Exception as exc:
            # Common on slow Macs: httpx.ReadTimeout while Ollama loads the LLM
            print("\nERROR talking to Ollama:", type(exc).__name__, "-", exc)
            print("Try this in another terminal first to warm up the model:")
            print(f'  ollama run {LLM_MODEL} "hello"')
            print("Then ask your question again here.\n")
            continue

        print("\nAnswer:")
        print(answer)
        print("\n" + sources)
        print()


if __name__ == "__main__":
    main()
