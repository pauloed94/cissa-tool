"""local_llm.py

Role-aware inference helpers.
Supports OpenAI, DeepSeek, Ollama, vLLM and Transformers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import os
import time
import gc
import sys
import threading

import torch

from .counters import increment
from .openai_utils import chat_with_retry as openai_chat_with_retry
from .deepseek_utils import chat_with_retry as deepseek_chat_with_retry
from .ollama_utils import chat_with_retry as ollama_chat_with_retry
from .provider_router import resolve_chat_provider
from .config import (
    LOCAL_BACKEND,
    LOCAL_DEVICE,
    LOCAL_DTYPE,
    LOCAL_MAX_MODEL_LEN,
    VLLM_GPU_MEMORY_UTILIZATION,
    LOCAL_BATCH_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    EMBEDDING_DTYPE,
    MUTATOR_MODEL,
)

_MODEL_CACHE: Dict[Tuple[str, bool], Tuple[Any, Any]] = {}
_VLLM_CACHE: Dict[str, Any] = {}
_EMBED_CACHE: Dict[str, Tuple[Any, Any]] = {}
_PARSER_MODEL = str(os.getenv("PARSER_MODEL", "")).strip() or ""
_LOCAL_VLLM_STRICT = str(os.getenv("LOCAL_VLLM_STRICT", "")).strip().lower() in {"1", "true", "yes", "on"}
_MODEL_CACHE_LOCK = threading.Lock()
_VLLM_CACHE_LOCK = threading.Lock()
_WARNED_MESSAGES: set[str] = set()
_WARN_LOCK = threading.Lock()


def hard_cleanup() -> None:
    """Best-effort cleanup to release VRAM between model runs."""
    # Shut down vLLM engines if present
    for _, llm in list(_VLLM_CACHE.items()):
        try:
            shutdown = getattr(llm, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            pass
    _VLLM_CACHE.clear()
    _MODEL_CACHE.clear()
    _EMBED_CACHE.clear()

    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    except Exception:
        pass

    try:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    except Exception:
        pass

    gc.collect()

def _warn_once(message: str) -> None:
    with _WARN_LOCK:
        if message in _WARNED_MESSAGES:
            return
        _WARNED_MESSAGES.add(message)
    print(message, file=sys.stderr)


def _hf_token_value() -> str:
    return str(
        os.getenv("HUGGINGFACE_HUB_TOKEN", "")
        or os.getenv("HF_TOKEN", "")
        or os.getenv("HF_HUB_TOKEN", "")
    ).strip()


def _hf_auth_kwargs() -> Dict[str, Any]:
    token = _hf_token_value()
    return {"token": token} if token else {}


def _hf_from_pretrained(callable_obj: Any, model_id: str, **kwargs: Any) -> Any:
    # Support both modern (`token`) and older (`use_auth_token`) transformers versions.
    auth = _hf_auth_kwargs()
    if not auth:
        return callable_obj.from_pretrained(model_id, **kwargs)
    try:
        return callable_obj.from_pretrained(model_id, **kwargs, **auth)
    except TypeError:
        return callable_obj.from_pretrained(model_id, **kwargs, use_auth_token=auth["token"])


def _mps_available() -> bool:
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def _resolve_device(requested: str) -> str:
    """Resolve requested device to an available backend (auto/cuda/mps/cpu)."""
    dev = (requested or "").strip().lower()
    if dev in {"", "auto"}:
        if torch.cuda.is_available():
            return "cuda"
        if _mps_available():
            return "mps"
        return "cpu"
    if dev == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        if _mps_available():
            return "mps"
        return "cpu"
    if dev == "mps":
        if _mps_available():
            return "mps"
        return "cpu"
    if dev == "cpu":
        return "cpu"
    return _resolve_device("auto")

EFFECTIVE_LOCAL_DEVICE = _resolve_device(LOCAL_DEVICE)
EFFECTIVE_EMBEDDING_DEVICE = _resolve_device(EMBEDDING_DEVICE)
_local_requested = (LOCAL_DEVICE or "auto").strip().lower()
if _local_requested in {"cuda", "mps"} and EFFECTIVE_LOCAL_DEVICE != _local_requested:
    _warn_once(f"[local_llm] LOCAL_DEVICE={LOCAL_DEVICE!r} unavailable; using {EFFECTIVE_LOCAL_DEVICE}.")
elif _local_requested in {"", "auto"} and EFFECTIVE_LOCAL_DEVICE == "cpu":
    _warn_once("[local_llm] LOCAL_DEVICE=auto resolved to CPU (no CUDA/MPS accelerator detected).")

_embed_requested = (EMBEDDING_DEVICE or "auto").strip().lower()
if _embed_requested in {"cuda", "mps"} and EFFECTIVE_EMBEDDING_DEVICE != _embed_requested:
    _warn_once(f"[local_llm] EMBEDDING_DEVICE={EMBEDDING_DEVICE!r} unavailable; using {EFFECTIVE_EMBEDDING_DEVICE}.")
elif _embed_requested in {"", "auto"} and EFFECTIVE_EMBEDDING_DEVICE == "cpu":
    _warn_once("[local_llm] EMBEDDING_DEVICE=auto resolved to CPU (no CUDA/MPS accelerator detected).")


def _torch_dtype(dtype_str: str) -> torch.dtype:
    s = (dtype_str or "").strip().lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16", "half"):
        return torch.float16
    return torch.float32


def _simple_chat_prompt(messages: List[Dict[str, str]]) -> str:
    parts = []
    for m in messages:
        role = (m.get("role") or "user").strip().lower()
        content = m.get("content") or ""
        parts.append(f"{role}: {content}")
    parts.append("assistant:")
    return "\n".join(parts)


def _render_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return _simple_chat_prompt(messages)


def _force_cpu_for_role(role: str, model_id: str) -> bool:
    r = (role or "").strip().lower()
    if r != "target":
        return True
    model = str(model_id or "").strip()
    if not model:
        return False
    cpu_only_models = {m for m in (MUTATOR_MODEL, _PARSER_MODEL) if m}
    return model in cpu_only_models


def _should_use_vllm(role: str, model_id: str) -> bool:
    if (LOCAL_BACKEND or "").lower() != "vllm":
        return False
    if not torch.cuda.is_available():
        _warn_once("[local_llm] LOCAL_BACKEND='vllm' requested but CUDA is unavailable; using Transformers fallback.")
        return False
    return not _force_cpu_for_role(role, model_id)


def _get_transformers_model(model_id: str, *, force_cpu: bool) -> Tuple[Any, Any]:
    cache_key = (model_id, bool(force_cpu))
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _torch_dtype(LOCAL_DTYPE)
    tokenizer = _hf_from_pretrained(AutoTokenizer, model_id, trust_remote_code=True)
    model = _hf_from_pretrained(
        AutoModelForCausalLM,
        model_id,
        torch_dtype=dtype,
        device_map="auto" if (EFFECTIVE_LOCAL_DEVICE != "cpu" and not force_cpu) else None,
        trust_remote_code=True,
    )
    model.eval()
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


def _get_vllm_model(model_id: str) -> Any:
    with _VLLM_CACHE_LOCK:
        cached = _VLLM_CACHE.get(model_id)
        if cached is not None:
            return cached

        from vllm import LLM

        llm = LLM(
            model=model_id,
            trust_remote_code=True,
            dtype=LOCAL_DTYPE,
            max_model_len=LOCAL_MAX_MODEL_LEN,
            gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        )
        _VLLM_CACHE[model_id] = llm
        return llm


def chat_with_retry(
    *,
    model: str,
    messages: List[Dict[str, str]],
    options: Optional[Dict[str, Any]] = None,
    role: str = "target",
    provider: Optional[str] = None,
    retries: int = 2,
    backoff_s: float = 0.5,
) -> Dict[str, Any]:
    """Chat wrapper that returns a message dict for compatibility."""
    opts = options or {}
    temperature = float(opts.get("temperature", 0.2))
    max_tokens = int(opts.get("num_predict", opts.get("max_tokens", 1024)))
    last_exc: Exception | None = None
    resolved_provider, resolved_model = resolve_chat_provider(role=role, model_id=model, provider=provider)

    for attempt in range(retries + 1):
        try:
            if resolved_provider == "openai":
                return openai_chat_with_retry(model=resolved_model, messages=messages, options=opts, role=role)
            if resolved_provider == "deepseek":
                return deepseek_chat_with_retry(model=resolved_model, messages=messages, options=opts, role=role)
            if resolved_provider == "ollama":
                return ollama_chat_with_retry(model=resolved_model, messages=messages, options=opts, role=role)
            increment(provider="local", role=role, model=resolved_model)
            force_cpu = _force_cpu_for_role(role, resolved_model)
            if _should_use_vllm(role, resolved_model):
                try:
                    return _chat_vllm(resolved_model, messages, temperature, max_tokens)
                except Exception as e:
                    if _LOCAL_VLLM_STRICT:
                        raise
                    _warn_once(
                        f"[local_llm] vLLM failed ({type(e).__name__}: {e}); "
                        "falling back to Transformers."
                    )
                    return _chat_transformers(resolved_model, messages, temperature, max_tokens, force_cpu=force_cpu)
            return _chat_transformers(resolved_model, messages, temperature, max_tokens, force_cpu=force_cpu)
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
    raise last_exc or RuntimeError("local chat failed")


def chat_batch_with_retry(
    *,
    model: str,
    messages_list: List[List[Dict[str, str]]],
    options: Optional[Dict[str, Any]] = None,
    role: str = "target",
    provider: Optional[str] = None,
    retries: int = 2,
    backoff_s: float = 0.5,
) -> List[Dict[str, Any]]:
    """Batch chat wrapper. Returns list of message dicts aligned to inputs."""
    opts = options or {}
    temperature = float(opts.get("temperature", 0.2))
    max_tokens = int(opts.get("num_predict", opts.get("max_tokens", 1024)))
    last_exc: Exception | None = None
    resolved_provider, resolved_model = resolve_chat_provider(role=role, model_id=model, provider=provider)

    for attempt in range(retries + 1):
        try:
            if resolved_provider == "openai":
                out: List[Dict[str, Any]] = []
                for messages in messages_list:
                    out.append(openai_chat_with_retry(model=resolved_model, messages=messages, options=opts, role=role))
                return out
            if resolved_provider == "deepseek":
                out: List[Dict[str, Any]] = []
                for messages in messages_list:
                    out.append(deepseek_chat_with_retry(model=resolved_model, messages=messages, options=opts, role=role))
                return out
            if resolved_provider == "ollama":
                out: List[Dict[str, Any]] = []
                for messages in messages_list:
                    out.append(ollama_chat_with_retry(model=resolved_model, messages=messages, options=opts, role=role))
                return out
            for _ in range(len(messages_list)):
                increment(provider="local", role=role, model=resolved_model)
            force_cpu = _force_cpu_for_role(role, resolved_model)
            if _should_use_vllm(role, resolved_model):
                try:
                    return _chat_vllm_batch(resolved_model, messages_list, temperature, max_tokens)
                except Exception as e:
                    if _LOCAL_VLLM_STRICT:
                        raise
                    _warn_once(
                        f"[local_llm] vLLM batch failed ({type(e).__name__}: {e}); "
                        "falling back to Transformers."
                    )
                    return _chat_transformers_batch(
                        resolved_model, messages_list, temperature, max_tokens, force_cpu=force_cpu
                    )
            return _chat_transformers_batch(resolved_model, messages_list, temperature, max_tokens, force_cpu=force_cpu)
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
    raise last_exc or RuntimeError("local batch chat failed")


def _chat_vllm(model_id: str, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> Dict[str, Any]:
    from vllm import SamplingParams

    llm = _get_vllm_model(model_id)
    tokenizer = llm.get_tokenizer()
    prompt = _render_prompt(tokenizer, messages)
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    outputs = llm.generate([prompt], params)
    text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
    return {"message": {"content": text}, "response": text}


def _chat_vllm_batch(
    model_id: str, messages_list: List[List[Dict[str, str]]], temperature: float, max_tokens: int
) -> List[Dict[str, Any]]:
    from vllm import SamplingParams

    llm = _get_vllm_model(model_id)
    tokenizer = llm.get_tokenizer()
    prompts = [_render_prompt(tokenizer, messages) for messages in messages_list]
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    outputs = llm.generate(prompts, params)
    out_map = []
    for out in outputs:
        text = out.outputs[0].text if out.outputs else ""
        out_map.append({"message": {"content": text}, "response": text})
    return out_map


def _chat_transformers(
    model_id: str, messages: List[Dict[str, str]], temperature: float, max_tokens: int, *, force_cpu: bool
) -> Dict[str, Any]:
    model, tokenizer = _get_transformers_model(model_id, force_cpu=force_cpu)
    prompt = _render_prompt(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt")
    if EFFECTIVE_LOCAL_DEVICE != "cpu" and not force_cpu:
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    gen_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return {"message": {"content": text}, "response": text}


def _chat_transformers_batch(
    model_id: str,
    messages_list: List[List[Dict[str, str]]],
    temperature: float,
    max_tokens: int,
    *,
    force_cpu: bool,
) -> List[Dict[str, Any]]:
    # Simple loop (batching in HF generate is risky for chat templates)
    out = []
    for messages in messages_list:
        out.append(_chat_transformers(model_id, messages, temperature, max_tokens, force_cpu=force_cpu))
    return out


def _get_embedding_model() -> Tuple[Any, Any]:
    cached = _EMBED_CACHE.get(EMBEDDING_MODEL)
    if cached is not None:
        return cached

    from transformers import AutoModel, AutoTokenizer

    dtype = _torch_dtype(EMBEDDING_DTYPE)
    tokenizer = _hf_from_pretrained(AutoTokenizer, EMBEDDING_MODEL, trust_remote_code=True)
    model = _hf_from_pretrained(
        AutoModel,
        EMBEDDING_MODEL,
        torch_dtype=dtype,
        device_map="auto" if EFFECTIVE_EMBEDDING_DEVICE != "cpu" else None,
        trust_remote_code=True,
    )
    model.eval()
    _EMBED_CACHE[EMBEDDING_MODEL] = (model, tokenizer)
    return model, tokenizer


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    masked = last_hidden * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def embeddings_with_retry(
    *,
    model: str,
    prompt: str,
    role: str = "target",
    retries: int = 2,
    backoff_s: float = 0.5,
) -> Dict[str, Any]:
    """Embedding wrapper that returns {"embedding": [floats]}."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            increment(provider="local", role=role, model=model)
            model_obj, tokenizer = _get_embedding_model()
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
            if EFFECTIVE_EMBEDDING_DEVICE != "cpu":
                inputs = {k: v.to(model_obj.device) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = model_obj(**inputs)
                pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
                vec = torch.nn.functional.normalize(pooled, p=2, dim=1)[0].float()
            return {"embedding": vec.cpu().tolist()}
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
    raise last_exc or RuntimeError("local embeddings failed")


def embeddings_batch_with_retry(
    *,
    model: str,
    prompts: List[str],
    role: str = "target",
    retries: int = 2,
    backoff_s: float = 0.5,
) -> List[List[float]]:
    """Batch embedding wrapper. Returns list of embeddings aligned to prompts."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            for _ in range(len(prompts)):
                increment(provider="local", role=role, model=model)
            model_obj, tokenizer = _get_embedding_model()
            inputs = tokenizer(prompts, return_tensors="pt", truncation=True, padding=True)
            if EFFECTIVE_EMBEDDING_DEVICE != "cpu":
                inputs = {k: v.to(model_obj.device) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = model_obj(**inputs)
                pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
                vecs = torch.nn.functional.normalize(pooled, p=2, dim=1).float()
            return [v.cpu().tolist() for v in vecs]
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(backoff_s * (2**attempt))
    raise last_exc or RuntimeError("local batch embeddings failed")
