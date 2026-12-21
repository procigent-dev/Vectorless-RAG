"""Phase 2 (Step 3): Groq LLM Answer Generation from Tree-Selected Raw PDF Pages."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from alerting import report_exception
from retriever import (
    DEFAULT_PDF_PATH,
    DEFAULT_TREE_PATH,
    PageExcerpt,
    TreeReasoningRetriever,
    TreeSelectionResult,
)

load_dotenv()

MODEL_NAME = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

ANSWER_SYSTEM_PROMPT = """You are the ORBIT-9 Mission Operations Assistant.
Answer the operator's question ONLY using the raw playbook pages provided below from ORBIT-9_Anomaly_Recovery_Playbook_ORB9-OPS-2026.pdf.

Rules:
1. Every factual claim, threshold, fault code, or command MUST cite the exact node_id and page_number, e.g., [node_id 5.2 | Page 7].
2. Preserve exact fault codes (e.g., ERR-COM-429), CLI commands (e.g., COM.QUEUE.PAUSE), and [H] two-person rule markers.
3. Do NOT invent or extrapolate procedures not present in the provided raw page text.
4. If the provided raw pages do not contain the answer, say so explicitly."""


@dataclass(frozen=True)
class RAGAnswer:
    """Grounded answer with tree-reasoning trace and fetched raw page excerpts."""

    query: str
    answer: str
    selection: TreeSelectionResult
    pages: list[PageExcerpt]


class Orbit9RAGService:
    """2-Phase Tree-Based Reasoning Vectorless RAG pipeline."""

    def __init__(
        self,
        tree_path: str = str(DEFAULT_TREE_PATH),
        pdf_path: str = str(DEFAULT_PDF_PATH),
    ) -> None:
        self.retriever = TreeReasoningRetriever(tree_path=tree_path, pdf_path=pdf_path)

    def _build_llm(self) -> ChatGroq:
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key or "your-" in api_key.lower() or "placeholder" in api_key.lower():
            exc = KeyError("GROQ_API_KEY is missing or still a placeholder.")
            report_exception("rag_service.py", exc, severity="P1", error_type="KeyError")
            raise exc
        return ChatGroq(model=MODEL_NAME, temperature=0.0, api_key=api_key)

    def _report_and_raise(self, exc: Exception) -> None:
        msg = str(exc).lower()
        if isinstance(exc, FileNotFoundError):
            report_exception("retriever.py", exc, severity="P1", error_type="FileNotFoundError")
        elif isinstance(exc, json.JSONDecodeError):
            report_exception("retriever.py", exc, severity="P2", error_type="JSONDecodeError")
        elif "429" in msg or "rate" in msg or "quota" in msg:
            report_exception("rag_service.py", exc, severity="P1", error_type="429_RateLimitError")
        elif "503" in msg or "timeout" in msg or "unavailable" in msg:
            report_exception("rag_service.py", exc, severity="P2", error_type="503_ServiceUnavailable")
        else:
            report_exception("rag_service.py", exc, severity="P1")
        raise exc

    def answer(self, query: str) -> RAGAnswer:
        """Run Step 1 (Tree Reasoning) -> Step 2 (Raw Page Fetch) -> Step 3 (Answer Generation)."""
        llm = self._build_llm()

        try:
            # Step 1: Node selection via LLM reasoning over orbit9_tree.json only
            selection = self.retriever.select_nodes(query, llm)
            # Step 2: Fetch full raw text of only the selected pages
            pages = self.retriever.fetch_raw_pages(selection.page_numbers)
        except Exception as exc:
            self._report_and_raise(exc)

        node_summary = ", ".join(
            f"node_id={n.node_id} (Page {n.page_number}: {n.title})"
            for n in selection.selected_nodes
        )
        raw_context = "\n\n---\n\n".join(
            f"=== Page {p.page_number} (Full Raw Text) ===\n{p.raw_text}"
            for p in pages
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", ANSWER_SYSTEM_PROMPT),
                (
                    "human",
                    "Selected Playbook Nodes: {nodes}\n\n"
                    "Extracted Raw Page Text:\n{context}\n\n"
                    "Operator Question: {question}",
                ),
            ]
        )
        messages = prompt.format_messages(nodes=node_summary, context=raw_context, question=query)

        try:
            # INTENTIONAL DEMO BUG: No retry/backoff/fallback for UiPath Maestro PR War-Room auto-patching
            response = llm.invoke(messages)
        except Exception as exc:
            self._report_and_raise(exc)

        content = response.content if isinstance(response.content, str) else str(response.content)
        return RAGAnswer(
            query=query,
            answer=content.strip(),
            selection=selection,
            pages=pages,
        )
