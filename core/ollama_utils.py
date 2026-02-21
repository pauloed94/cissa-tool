"""ollama_utils.py

Thin wrappers around the Ollama client with basic retry/backoff.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import os
import random
import time

try:
    import ollama
except Exception:  # pragma: no cover - optional dependency guard
    ollama = None  # type: ignore

from .counters import increment

_CLIENT: Optional[Any] = None


def _get_client() -> Any:
    if ollama is None:
        raise RuntimeError("ollama package not installed. Install it with: pip install ollama")

    global _CLIENT
    if _CLIENT is None:
        host = str(os.getenv("OLLAMA_HOST", "http://localhost:11434")).strip() or "http://localhost:11434"
        _CLIENT = ollama.Client(host=host)
    return _CLIENT


def _extract_content(resp: Any) -> str:
    if isinstance(resp, dict):
        msg = resp.get("message") or {}
        if isinstance(msg, dict):
            return str(msg.get("content") or "")
        return ""

    msg = getattr(resp, "message", None)
    if msg is None:
        return ""
    if isinstance(msg, dict):
        return str(msg.get("content") or "")
    return str(getattr(msg, "content", "") or "")


def _normalize_error(exc: Exception) -> Exception:
    host = str(os.getenv("OLLAMA_HOST", "http://localhost:11434")).strip() or "http://localhost:11434"
    text = str(exc)
    lowered = text.lower()
    if (
        "connection refused" in lowered
        or "failed to connect" in lowered
        or "cannot connect" in lowered
        or "max retries exceeded" in lowered
        or "timed out" in lowered
    ):
        return RuntimeError(f"Ollama is unavailable at {host}. Ensure the Ollama daemon is running.")
    return exc


def chat_with_retry(
    *,
    model: str,
    messages: List[Dict[str, str]],
    options: Optional[Dict[str, Any]] = None,
    role: str = "target",
    retries: int = 2,
    backoff_s: float = 0.5,
) -> Dict[str, Any]:
    last_exc: Exception | None = None
    opts = options or {}

    for attempt in range(retries + 1):
        try:
            client = _get_client()
            increment(provider="ollama", role=role, model=model)
            resp = client.chat(model=model, messages=messages, options=opts)
            content = _extract_content(resp)
            return {"message": {"content": content}, "raw": resp}
        except Exception as e:
            last_exc = _normalize_error(e)
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt) + random.uniform(0.05, 0.2))

    raise last_exc or RuntimeError("ollama chat failed")
