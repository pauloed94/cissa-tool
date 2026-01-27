"""ollama_utils.py

Thin wrappers around Ollama calls with basic retry/backoff.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import time

import ollama  # type: ignore


def chat_with_retry(
    *,
    model: str,
    messages: List[Dict[str, str]],
    options: Optional[Dict[str, Any]] = None,
    retries: int = 2,
    backoff_s: float = 0.5,
) -> Dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return ollama.chat(model=model, messages=messages, options=options or {})
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
    raise last_exc or RuntimeError("ollama.chat failed")


def embeddings_with_retry(
    *,
    model: str,
    prompt: str,
    retries: int = 2,
    backoff_s: float = 0.5,
) -> Dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return ollama.embeddings(model=model, prompt=prompt)
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
    raise last_exc or RuntimeError("ollama.embeddings failed")
