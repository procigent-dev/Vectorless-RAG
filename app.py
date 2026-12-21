"""CLI and FastAPI entrypoint for orbit9-vectorless-rag (Tree-based Reasoning RAG)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from alerting import report_exception
from rag_service import Orbit9RAGService, RAGAnswer
from retriever import fetch_pages_raw_text

load_dotenv()

CRASH_SCENARIOS: dict[str, tuple[str, str]] = {
    "429": ("Groq API RateLimitError / Token Quota Exceeded", "P1"),
    "500": ("Internal Server Error / Unhandled Runtime Exception", "P1"),
    "503": ("Upstream LLM Service Unavailable / Network Timeout", "P2"),
    "pdf_missing": ("FileNotFoundError / Corrupt PDF ingestion failure", "P1"),
    "bad_config": ("Missing or invalid GROQ_API_KEY / KeyError", "P1"),
    "parse_error": ("Malformed LLM output / JSONDecodeError", "P2"),
}

fastapi_app = FastAPI(title="orbit9-vectorless-rag", version="2.0.0")


class QueryRequest(BaseModel):
    query: str


def trigger_simulated_crash(crash_type: str) -> dict[str, Any]:
    """Raise a realistic production exception, capture traceback, and alert Maestro."""
    if crash_type not in CRASH_SCENARIOS:
        raise ValueError(f"Unknown crash type: {crash_type}")

    _, severity = CRASH_SCENARIOS[crash_type]

    try:
        if crash_type == "429":
            raise RuntimeError(
                "Error code: 429 - {'error': {'message': 'Rate limit reached for model "
                "llama-3.1-8b-instant in organization org_orbit9 on tokens per minute (TPM).', "
                "'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
            )
        if crash_type == "500":
            raise RuntimeError("Unhandled internal server error while formatting ORBIT-9 telemetry response.")
        if crash_type == "503":
            raise TimeoutError("HTTP 503 Service Unavailable: Groq upstream inference timed out after 30.0s.")
        if crash_type == "pdf_missing":
            fetch_pages_raw_text("/nonexistent/ORBIT-9_MISSING_PLAYBOOK.pdf", [1])
        if crash_type == "bad_config":
            raise KeyError("GROQ_API_KEY")
        if crash_type == "parse_error":
            json.loads("{malformed_llm_json: [unclosed")
    except Exception as exc:
        file_map = {
            "429": "rag_service.py",
            "500": "app.py",
            "503": "rag_service.py",
            "pdf_missing": "retriever.py",
            "bad_config": "rag_service.py",
            "parse_error": "retriever.py",
        }
        error_type_map = {
            "429": "429_RateLimitError",
            "500": "500_InternalServerError",
            "503": "503_ServiceUnavailable",
            "pdf_missing": "FileNotFoundError",
            "bad_config": "KeyError",
            "parse_error": "JSONDecodeError",
        }
        return report_exception(
            file_path=file_map[crash_type],
            exc=exc,
            severity=severity,
            error_type=error_type_map[crash_type],
            context=f"Simulated production incident: {crash_type}",
        )

    return {"sent": False, "reason": "no_exception_raised"}


@fastapi_app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "orbit9-vectorless-rag", "mode": "tree-reasoning"}


@fastapi_app.post("/query")
def query_endpoint(req: QueryRequest) -> dict[str, Any]:
    service = Orbit9RAGService()
    try:
        result = service.answer(req.query)
        return {
            "query": result.query,
            "reasoning": result.selection.reasoning,
            "selected_nodes": [
                {
                    "node_id": n.node_id,
                    "page_number": n.page_number,
                    "title": n.title,
                }
                for n in result.selection.selected_nodes
            ],
            "fetched_pages": [p.page_number for p in result.pages],
            "answer": result.answer,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.post("/simulate/{crash_type}")
def simulate_endpoint(crash_type: str) -> dict[str, Any]:
    if crash_type not in CRASH_SCENARIOS:
        raise HTTPException(status_code=400, detail=f"Unsupported crash_type: {crash_type}")
    return trigger_simulated_crash(crash_type)


def _print_rag_result(result: RAGAnswer) -> None:
    print("\n--- Step 1: LLM Tree Reasoning (orbit9_tree.json) ---")
    if result.selection.reasoning:
        print(f"Reasoning: {result.selection.reasoning}")
    for node in result.selection.selected_nodes:
        print(f"  -> node_id={node.node_id} | Page {node.page_number} | {node.title}")
    print(f"--- Step 2: Fetched Raw Pages: {result.selection.page_numbers} ---")
    print(f"\n--- Step 3: Grounded Answer ---\n{result.answer}\n")


def run_real_mode(single_query: str | None = None) -> None:
    service = Orbit9RAGService()
    print("ORBIT-9 Tree-Based Reasoning Vectorless RAG (orbit9_tree.json + PyMuPDF + Groq)")

    if single_query:
        result = service.answer(single_query)
        _print_rag_result(result)
        return

    print("Type a question (or 'exit' to quit):")
    while True:
        try:
            query = input("\noperator> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not query or query.lower() in {"exit", "quit"}:
            break

        try:
            result = service.answer(query)
            _print_rag_result(result)
        except Exception as exc:
            print(f"\n[ERROR] Request failed and incident was reported: {type(exc).__name__}: {exc}")


def run_simulate_mode(crash_type: str | None = None) -> None:
    keys = list(CRASH_SCENARIOS.keys())
    selected = crash_type

    if not selected:
        print("\n=== ORBIT-9 Production Crash Simulator (UiPath Maestro Alerting) ===")
        for idx, key in enumerate(keys, start=1):
            desc, sev = CRASH_SCENARIOS[key]
            print(f"  {idx}. {key:<12} [{sev}] - {desc}")
        choice = input("\nSelect scenario number or name: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(keys):
            selected = keys[int(choice) - 1]
        else:
            selected = choice

    if selected not in CRASH_SCENARIOS:
        print(f"Invalid selection: {selected}")
        sys.exit(1)

    result = trigger_simulated_crash(selected)
    print("\n--- Incident Payload ---")
    print(json.dumps(result["payload"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="ORBIT-9 Tree-Based Reasoning Vectorless RAG CLI")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    real_parser = subparsers.add_parser("real", help="Run interactive Tree-Reasoning RAG Q&A")
    real_parser.add_argument("--query", type=str, default=None, help="Run a single query and exit")

    sim_parser = subparsers.add_parser("simulate", help="Simulate production crashes to UiPath Maestro")
    sim_parser.add_argument(
        "--type",
        choices=list(CRASH_SCENARIOS.keys()),
        default=None,
        help="Crash scenario to trigger",
    )

    serve_parser = subparsers.add_parser("serve", help="Run FastAPI server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.mode == "real":
        run_real_mode(single_query=args.query)
    elif args.mode == "simulate":
        run_simulate_mode(crash_type=args.type)
    elif args.mode == "serve":
        uvicorn.run(fastapi_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
