"""deepseek_utils.py

Thin wrappers around DeepSeek API (OpenAI-compatible) with basic retry/backoff.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import os
import random
import time

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency guard
    OpenAI = None  # type: ignore

from .counters import increment
from .rate_limit import RequestRateLimiter

_CLIENT: Optional["OpenAI"] = None
_LIMITER = RequestRateLimiter(int(os.getenv("DEEPSEEK_RPM_LIMIT", "90")))


def _rate_limit_enabled() -> bool:
    return str(os.getenv("API_RATE_LIMIT_ENABLED", "0")).strip().lower() in ("1", "true", "yes", "on")


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    v = headers.get("retry-after") or headers.get("Retry-After")
    if not v:
        return None
    try:
        return max(0.0, float(v))
    except Exception:
        return None


def _is_rate_limit_error(exc: Exception) -> bool:
    s = str(exc).lower()
    return "rate limit" in s or "429" in s or "too many requests" in s


def _get_client() -> "OpenAI":
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Install it with: pip install openai")
    api_key = str(os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set.")
    base_url = str(os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")).strip()

    global _CLIENT
    if _CLIENT is None:
        timeout_s = float(os.getenv("DEEPSEEK_TIMEOUT_S", "45"))
        _CLIENT = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0)
    return _CLIENT


def chat_with_retry(
    *,
    model: str,
    messages: List[Dict[str, str]],
    options: Optional[Dict[str, Any]] = None,
    role: str = "mutator",
    retries: int = 2,
    backoff_s: float = 0.5,
) -> Dict[str, Any]:
    last_exc: Exception | None = None
    rl_enabled = _rate_limit_enabled()
    max_retries = max(retries, int(os.getenv("DEEPSEEK_MAX_RETRIES", str(retries)))) if rl_enabled else retries
    base_backoff = float(os.getenv("DEEPSEEK_BACKOFF_S", str(backoff_s))) if rl_enabled else backoff_s
    max_backoff = float(os.getenv("DEEPSEEK_MAX_BACKOFF_S", "30"))
    burst_pause_after = int(os.getenv("DEEPSEEK_RATE_LIMIT_STREAK", "3"))
    burst_pause_s = float(os.getenv("DEEPSEEK_RATE_LIMIT_PAUSE_S", "45"))
    rate_limit_streak = 0
    temperature = None
    max_tokens = None
    if options:
        temperature = options.get("temperature", None)
        max_tokens = options.get("num_predict", None) or options.get("max_tokens", None)

    for attempt in range(max_retries + 1):
        try:
            if rl_enabled:
                _LIMITER.wait_for_slot()
            client = _get_client()
            increment(provider="deepseek", role=role, model=model)
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            rate_limit_streak = 0
            content = ""
            if getattr(resp, "choices", None):
                msg = resp.choices[0].message
                content = getattr(msg, "content", "") or ""
            return {"message": {"content": content}, "raw": resp}
        except Exception as e:
            last_exc = e
            if attempt < max_retries:
                if rl_enabled:
                    retry_after = _extract_retry_after_seconds(e)
                    backoff = min(max_backoff, base_backoff * (2**attempt))
                    wait_s = retry_after if retry_after is not None else backoff
                    wait_s += random.uniform(0.1, 0.5)
                    if _is_rate_limit_error(e):
                        rate_limit_streak += 1
                        if rate_limit_streak >= burst_pause_after:
                            wait_s = max(wait_s, burst_pause_s)
                    else:
                        rate_limit_streak = 0
                else:
                    wait_s = backoff_s * (2**attempt)
                time.sleep(wait_s)
    raise last_exc or RuntimeError("deepseek.chat.completions failed")
