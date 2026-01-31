"""openai_utils.py

Thin wrappers around OpenAI SDK calls with basic retry/backoff.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import time

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - import guard for optional dependency
    OpenAI = None  # type: ignore

from .counters import increment
_CLIENT: Optional["OpenAI"] = None


def _get_client() -> "OpenAI":
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Install it with: pip install openai")
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()
    return _CLIENT


def chat_with_retry(
    *,
    model: str,
    messages: List[Dict[str, str]],
    options: Optional[Dict[str, Any]] = None,
    role: str = "judge",
    retries: int = 2,
    backoff_s: float = 0.5,
) -> Dict[str, Any]:
    last_exc: Exception | None = None
    temperature = None
    max_tokens = None
    if options:
        temperature = options.get("temperature", None)
        max_tokens = options.get("num_predict", None) or options.get("max_tokens", None)

    for attempt in range(retries + 1):
        try:
            client = _get_client()
            increment(provider="openai", role=role, model=model)
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = ""
            if getattr(resp, "choices", None):
                msg = resp.choices[0].message
                content = getattr(msg, "content", "") or ""
            return {"message": {"content": content}, "raw": resp}
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
    raise last_exc or RuntimeError("openai.chat.completions failed")
