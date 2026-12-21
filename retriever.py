"""Phase 2 and step 2 LLM Tree-Reasoning Node Selector + PyMuPDF Raw Page Fetcher."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

DEFAULT_PDF_PATH = Path(__file__).resolve().parent / "ORBIT-9_Anomaly_Recovery_Playbook_ORB9-OPS-2026.pdf"
DEFAULT_TREE_PATH = Path(__file__).resolve().parent / "orbit9_tree.json"

NODE_SELECTION_SYSTEM_PROMPT = """You are the ORBIT-9 Playbook Tree-Reasoning Retriever.
You are given ONLY a lightweight hierarchical JSON table of contents (`orbit9_tree.json`) containing node_id, title, summary, and page_number for each section.

Your task:
1. Reason over the `title` and `summary` fields to identify the most relevant section node(s) for the operator's question.
2. Return STRICTLY valid JSON (no markdown fences, no extra prose) in this exact schema:
{{
  "reasoning": "1-2 sentence explanation of why these nodes were selected",
  "selected_nodes": [
    {{"node_id": "5.2", "page_number": 7, "title": "Exponential Backoff Retry Formula & Window Timing"}}
  ]
}}
Select 1 to 3 of the most relevant nodes."""


@dataclass(frozen=True)
class SelectedNode:
    """A section node selected by LLM tree reasoning."""

    node_id: str
    page_number: int
    title: str


@dataclass(frozen=True)
class TreeSelectionResult:
    """Result of Phase 2 Step 1 (LLM reasoning over orbit9_tree.json)."""

    reasoning: str
    selected_nodes: list[SelectedNode]
    page_numbers: list[int]


@dataclass(frozen=True)
class PageExcerpt:
    """Full raw text extracted from a selected PDF page."""

    page_number: int
    raw_text: str


def _strip_json_fences(raw: str) -> str:
    """Remove optional ```json ... ``` wrappers if the LLM emits them."""
    cleaned = raw.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, re.DOTALL | re.IGNORECASE)
    return fence_match.group(1).strip() if fence_match else cleaned


def _index_tree_nodes(nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build a flat lookup map of node_id -> node dict from the hierarchical tree."""
    index: dict[str, dict[str, Any]] = {}
    for node in nodes:
        index[str(node["node_id"])] = node
        children = node.get("children", [])
        if children:
            index.update(_index_tree_nodes(children))
    return index


def fetch_pages_raw_text(
    pdf_path: str | Path,
    page_numbers: list[int],
) -> list[PageExcerpt]:
    """Step 2: Open the PDF with PyMuPDF and extract full raw text of ONLY selected pages."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Playbook PDF not found at: {path}")

    unique_pages = sorted({p for p in page_numbers if p >= 1})
    excerpts: list[PageExcerpt] = []

    with pymupdf.open(path) as doc:
        for page_num in unique_pages:
            if page_num > doc.page_count:
                continue
            raw_text = doc.load_page(page_num - 1).get_text("text").strip()
            excerpts.append(PageExcerpt(page_number=page_num, raw_text=raw_text))

    return excerpts


class TreeReasoningRetriever:
    """Vectorless Tree-based Reasoning Retriever (zero embeddings, zero BM25)."""

    def __init__(
        self,
        tree_path: str | Path = DEFAULT_TREE_PATH,
        pdf_path: str | Path = DEFAULT_PDF_PATH,
    ) -> None:
        self.tree_path = Path(tree_path)
        self.pdf_path = Path(pdf_path)
        self._tree_data: dict[str, Any] | None = None
        self._node_index: dict[str, dict[str, Any]] = {}

    def load_tree(self) -> dict[str, Any]:
        """Load orbit9_tree.json from disk."""
        if self._tree_data is None:
            if not self.tree_path.is_file():
                raise FileNotFoundError(
                    f"Tree index not found at {self.tree_path}. Run `python tree_builder.py` first."
                )
            self._tree_data = json.loads(self.tree_path.read_text(encoding="utf-8"))
            self._node_index = _index_tree_nodes(self._tree_data.get("nodes", []))
        return self._tree_data

    def select_nodes(self, query: str, llm: ChatGroq) -> TreeSelectionResult:
        """Step 1: Send ONLY orbit9_tree.json + question to Groq LLM for node selection."""
        tree_data = self.load_tree()
        tree_json_str = json.dumps(tree_data["nodes"], indent=2)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", NODE_SELECTION_SYSTEM_PROMPT),
                (
                    "human",
                    "JSON Tree (`orbit9_tree.json`):\n{tree_json}\n\nOperator Question: {question}",
                ),
            ]
        )
        messages = prompt.format_messages(tree_json=tree_json_str, question=query)

        # INTENTIONAL DEMO BUG: No retry/backoff/fallback for UiPath Maestro PR War-Room auto-patching
        response = llm.invoke(messages)
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = json.loads(_strip_json_fences(content))

        raw_selected = parsed.get("selected_nodes", [])
        if not isinstance(raw_selected, list) or not raw_selected:
            raise ValueError("LLM tree reasoning returned no selected_nodes.")

        selected_nodes: list[SelectedNode] = []
        pages_to_fetch: set[int] = set()

        for item in raw_selected:
            node_id = str(item["node_id"])
            tree_node = self._node_index.get(node_id)
            start_page = int(tree_node["page_number"]) if tree_node else int(item["page_number"])
            end_page = int(tree_node.get("end_page", start_page)) if tree_node else start_page
            title = str(tree_node["title"]) if tree_node else str(item.get("title", ""))

            selected_nodes.append(SelectedNode(node_id=node_id, page_number=start_page, title=title))
            for p in range(start_page, end_page + 1):
                pages_to_fetch.add(p)

        return TreeSelectionResult(
            reasoning=str(parsed.get("reasoning", "")).strip(),
            selected_nodes=selected_nodes,
            page_numbers=sorted(pages_to_fetch),
        )

    def fetch_raw_pages(self, page_numbers: list[int]) -> list[PageExcerpt]:
        """Step 2: Fetch full raw text of selected pages from the PDF via PyMuPDF."""
        return fetch_pages_raw_text(self.pdf_path, page_numbers)
