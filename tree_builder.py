"""Phase 1: Hierarchical JSON Tree Builder for ORBIT-9 Anomaly Recovery Playbook."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pymupdf
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from alerting import report_exception

load_dotenv()

DEFAULT_PDF_PATH = Path(__file__).resolve().parent / "ORBIT-9_Anomaly_Recovery_Playbook_ORB9-OPS-2026.pdf"
DEFAULT_TREE_PATH = Path(__file__).resolve().parent / "orbit9_tree.json"
MODEL_NAME = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

_HEADER_RE = re.compile(
    r"^ORB9-OPS-2026\s+·\s+Rev\s+[\d.]+\s+·\s+ORBIT-9.*$",
    re.MULTILINE,
)
_PAGE_FOOTER_RE = re.compile(r"^Page\s+\d+\s*$", re.MULTILINE)
_TOC_NUMBERED_RE = re.compile(r"^(\d+\.\d+)\s+(.+)$")
_TOC_APPENDIX_RE = re.compile(r"^Appendix\s+([A-Z]):\s+(.+)$")


def _clean_page_text(raw_text: str) -> str:
    """Strip repeating header and footer lines from a page."""
    cleaned = _HEADER_RE.sub("", raw_text)
    cleaned = _PAGE_FOOTER_RE.sub("", cleaned)
    return "\n".join(line.rstrip() for line in cleaned.splitlines()).strip()


def _get_groq_llm() -> ChatGroq:
    """Initialize ChatGroq strictly from GROQ_API_KEY in .env."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    lowered = api_key.lower()
    if not api_key or any(marker in lowered for marker in ("your-", "placeholder", "<", ">")):
        exc = KeyError(
            "GROQ_API_KEY is missing or still a placeholder in .env. "
            "Set a valid GROQ_API_KEY before running tree_builder.py."
        )
        report_exception("tree_builder.py", exc, severity="P1", error_type="KeyError")
        raise exc
    return ChatGroq(model=MODEL_NAME, temperature=0.0, api_key=api_key)


def _extract_section_text(
    pages_text: dict[int, str],
    page_num: int,
    node_id: str,
    title: str,
    next_heading: str | None,
) -> str:
    """Extract the body text for a section from its page."""
    page_text = pages_text.get(page_num, "")
    if not page_text:
        return ""

    heading_pattern = (
        rf"Appendix\s+{re.escape(node_id)}:\s*{re.escape(title)}"
        if node_id.isalpha()
        else rf"{re.escape(node_id)}\s+{re.escape(title)}"
    )
    start_match = re.search(heading_pattern, page_text)
    start_idx = start_match.start() if start_match else 0

    end_idx = len(page_text)
    if next_heading:
        end_match = re.search(re.escape(next_heading), page_text[start_idx + 1 :])
        if end_match:
            end_idx = start_idx + 1 + end_match.start()

    return page_text[start_idx:end_idx].strip()


def _summarize_with_llm(llm: ChatGroq, node_id: str, title: str, section_text: str) -> str:
    """Use Groq LLM to produce a concise 1-2 sentence summary with key codes/commands."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Summarize the given spacecraft operations playbook section in 1-2 concise sentences. "
                "Include any key fault codes (ERR-*) and CLI commands mentioned. Return plain text only.",
            ),
            (
                "human",
                "Section {node_id}: {title}\n\nText:\n{text}",
            ),
        ]
    )
    messages = prompt.format_messages(node_id=node_id, title=title, text=section_text[:3500])
    response = llm.invoke(messages)
    content = response.content if isinstance(response.content, str) else str(response.content)
    return " ".join(content.strip().split())


def _parse_toc_entries(toc_text: str) -> list[dict[str, Any]]:
    """Parse Table of Contents lines (heading line followed by page number line)."""
    entries: list[dict[str, Any]] = []
    lines = [" ".join(raw.split()) for raw in toc_text.splitlines() if raw.strip()]
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        num_match = _TOC_NUMBERED_RE.match(line)
        app_match = _TOC_APPENDIX_RE.match(line)

        if (num_match or app_match) and idx + 1 < len(lines) and lines[idx + 1].isdigit():
            page_num = int(lines[idx + 1])
            if num_match:
                node_id, title = num_match.groups()
                entries.append(
                    {
                        "node_id": node_id,
                        "title": title.strip(),
                        "page_number": page_num,
                        "is_parent": node_id.endswith(".0"),
                    }
                )
            elif app_match:
                letter, title = app_match.groups()
                entries.append(
                    {
                        "node_id": letter,
                        "title": f"Appendix {letter}: {title.strip()}",
                        "page_number": page_num,
                        "is_parent": True,
                    }
                )
            idx += 2
            continue

        idx += 1

    return entries


def build_playbook_tree(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    output_path: str | Path = DEFAULT_TREE_PATH,
) -> dict[str, Any]:
    """Build and persist the hierarchical JSON tree using Groq LLM summaries."""
    llm = _get_groq_llm()

    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        exc = FileNotFoundError(f"Playbook PDF not found at: {pdf_file}")
        report_exception("tree_builder.py", exc, severity="P1", error_type="FileNotFoundError")
        raise exc

    pages_text: dict[int, str] = {}
    with pymupdf.open(pdf_file) as doc:
        if doc.page_count == 0:
            raise ValueError(f"Playbook PDF is empty: {pdf_file}")
        for idx in range(doc.page_count):
            pages_text[idx + 1] = _clean_page_text(doc.load_page(idx).get_text("text"))

    toc_entries = _parse_toc_entries(pages_text.get(2, ""))
    if not toc_entries:
        raise ValueError("Failed to parse Table of Contents from Page 2.")

    print(f"[tree_builder] Generating section summaries with Groq ({MODEL_NAME})...")

    nodes_by_id: dict[str, dict[str, Any]] = {}
    top_level_nodes: list[dict[str, Any]] = []

    for idx, entry in enumerate(toc_entries):
        node_id = entry["node_id"]
        title = entry["title"]
        page_num = entry["page_number"]

        next_heading: str | None = None
        if idx + 1 < len(toc_entries) and toc_entries[idx + 1]["page_number"] == page_num:
            nxt = toc_entries[idx + 1]
            next_heading = nxt["title"] if nxt["node_id"].isalpha() else f"{nxt['node_id']} {nxt['title']}"

        section_text = _extract_section_text(pages_text, page_num, node_id, title, next_heading)
        summary = _summarize_with_llm(llm, node_id, title, section_text)

        node: dict[str, Any] = {
            "node_id": node_id,
            "title": title,
            "summary": summary,
            "page_number": page_num,
            "children": [],
        }
        nodes_by_id[node_id] = node

        if entry["is_parent"]:
            top_level_nodes.append(node)
        else:
            parent_id = f"{node_id.split('.')[0]}.0"
            parent = nodes_by_id.get(parent_id)
            if parent is not None:
                parent["children"].append(node)
            else:
                top_level_nodes.append(node)

    for node in top_level_nodes:
        if node["children"]:
            max_child_page = max(child["page_number"] for child in node["children"])
            if max_child_page > node["page_number"]:
                node["end_page"] = max_child_page

    tree_doc = {
        "document": pdf_file.name,
        "doc_id": "ORB9-OPS-2026",
        "revision": "3.4",
        "total_pages": len(pages_text),
        "nodes": top_level_nodes,
    }

    out_file = Path(output_path)
    out_file.write_text(json.dumps(tree_doc, indent=2), encoding="utf-8")
    return tree_doc


def count_nodes(nodes: list[dict[str, Any]]) -> int:
    """Recursively count total nodes in the tree."""
    return sum(1 + count_nodes(n.get("children", [])) for n in nodes)


if __name__ == "__main__":
    tree = build_playbook_tree()
    total = count_nodes(tree["nodes"])
    print(f"[tree_builder] Saved {DEFAULT_TREE_PATH.name} with {total} total nodes ({len(tree['nodes'])} top-level).")
