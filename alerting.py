"""Unified exception-to-UiPath-Maestro webhook reporter."""

from __future__ import annotations

import os
import traceback
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

REPO_NAME = "orbit9-vectorless-rag"
VALID_SEVERITIES = {"P1", "P2", "P3"}
_PLACEHOLDER_MARKERS = ("your-", "your_", "placeholder", "example.com", "<", ">", "changeme")


def _is_placeholder_url(url: str) -> bool:
    """Return True when the webhook URL is empty or still a template placeholder."""
    lowered = url.strip().lower()
    if not lowered:
        return True
    if not (lowered.startswith("http://") or lowered.startswith("https://")):
        return True
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def send_incident_alert(
    file_path: str,
    error_type: str,
    severity: str,
    error_log: str,
) -> dict[str, Any]:
    """Send a structured incident payload to UiPath Maestro.

    Gracefully skips the HTTP POST if MAESTRO_WEBHOOK_URL is missing or a placeholder.
    """
    normalized_severity = severity.upper().strip()
    if normalized_severity not in VALID_SEVERITIES:
        normalized_severity = "P2"

    payload: dict[str, str] = {
        "repo": REPO_NAME,
        "file_path": file_path,
        "error_type": error_type,
        "severity": normalized_severity,
        "error_log": error_log,
    }

    webhook_url = os.environ.get("MAESTRO_WEBHOOK_URL", "").strip()
    if _is_placeholder_url(webhook_url):
        print(
            "[alerting] MAESTRO_WEBHOOK_URL is missing or a placeholder; "
            f"skipping HTTP POST for {error_type} ({normalized_severity})."
        )
        return {
            "sent": False,
            "reason": "missing_or_placeholder",
            "payload": payload,
        }

    try:
        response = requests.post(webhook_url, json=payload, timeout=10)
        response.raise_for_status()
        print(
            f"[alerting] Incident sent to UiPath Maestro "
            f"(HTTP {response.status_code}): {error_type} [{normalized_severity}]"
        )
        return {
            "sent": True,
            "status_code": response.status_code,
            "payload": payload,
        }
    except requests.RequestException as exc:
        print(f"[alerting] Failed to deliver incident webhook to {webhook_url}: {exc}")
        return {
            "sent": False,
            "reason": str(exc),
            "payload": payload,
        }


def report_exception(
    file_path: str,
    exc: BaseException,
    severity: str = "P2",
    error_type: str | None = None,
    context: str = "",
) -> dict[str, Any]:
    """Capture the active traceback and forward it to send_incident_alert."""
    tb = traceback.format_exc()
    if tb.strip() == "NoneType: None":
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    full_log = f"{context}\n{tb}".strip() if context else tb.strip()
    resolved_type = error_type or type(exc).__name__
    return send_incident_alert(
        file_path=file_path,
        error_type=resolved_type,
        severity=severity,
        error_log=full_log,
    )
