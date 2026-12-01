"""Cached REST client routing all LLM JSON calls through Princeton's Portkey gateway."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "llm"
USAGE_LOG = CACHE_DIR / "usage_log.jsonl"

PORTKEY_URL = os.environ.get("PORTKEY_BASE_URL", "https://api.portkey.ai/v1").rstrip("/") + "/chat/completions"

DEFAULT_PROPOSER_MODEL = "gemini-2.5-flash"
DEFAULT_VERIFIER_MODEL = "gemini-3-flash-preview"


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _safe_json_loads(text: str):
    s = _strip_json_fences(text)
    try:
        return json.loads(s, strict=False)
    except json.JSONDecodeError:
        # Repair unescaped LaTeX backslashes like \theta, \mathcal, \alpha inside JSON strings
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)
        return json.loads(repaired, strict=False)


def _legacy_tc(model: str) -> dict | None:
    """Keep cache-key compatibility with previously cached Gemini responses."""
    if "gemini-3" in model:
        return {"thinkingLevel": "low"}
    if "gemini-2.5" in model:
        return {"thinkingBudget": 1024}
    return None


def generate_json(
    prompt: str,
    *,
    system: str = "",
    model: str = DEFAULT_PROPOSER_MODEL,
    temperature: float = 0.0,
    max_output_tokens: int = 8192,
    use_cache: bool = True,
    tries: int = 5,
) -> dict:
    """Call an LLM through Portkey expecting JSON output, with SHA-256 disk caching and token logging."""
    tc = _legacy_tc(model)
    cache_key = hashlib.sha256(
        json.dumps({"model": model, "system": system, "prompt": prompt, "temp": temperature, "tc": tc}, sort_keys=True).encode()
    ).hexdigest()
    cache_path = CACHE_DIR / model / f"{cache_key}.json"
    if use_cache and cache_path.exists():
        return json.loads(cache_path.read_text())

    api_key = os.environ.get("PORTKEY_API_KEY")
    if not api_key:
        raise RuntimeError("PORTKEY_API_KEY is not set in the environment (source ~/.bashrc first).")

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    # Reasoning models: bound reasoning_effort='low' for speed & cost efficiency
    is_oai_reasoning = bool(re.match(r"^(?:gpt-5|o[134])", model))
    if is_oai_reasoning:
        payload["max_completion_tokens"] = max_output_tokens
        payload["reasoning_effort"] = "low"
    else:
        payload["temperature"] = temperature
        payload["max_tokens"] = max_output_tokens
        if "gemini-2.5" in model or "gemini-3" in model:
            payload["reasoning_effort"] = "low"

    headers = {
        "x-portkey-api-key": api_key,
        "Content-Type": "application/json",
    }

    last_err = None
    for attempt in range(tries):
        try:
            r = requests.post(PORTKEY_URL, headers=headers, json=payload, timeout=120)
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}: {r.text[:250]}"
                time.sleep(min(2 * (2 ** attempt), 30))
                continue
            r.raise_for_status()
            data = r.json()
            raw = data["choices"][0]["message"]["content"]
            parsed = _safe_json_loads(raw)
            usage = data.get("usage") or {}
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(USAGE_LOG, "a") as uf:
                uf.write(json.dumps({"ts": int(time.time()), "model": model, "usage": usage}) + chr(10))
            if use_cache:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(parsed, ensure_ascii=False))
            return parsed
        except (requests.RequestException, KeyError, IndexError, json.JSONDecodeError) as e:
            last_err = e
            if isinstance(e, json.JSONDecodeError) and not is_oai_reasoning:
                payload["temperature"] = min(0.3, temperature + 0.1 * (attempt + 1))
            if attempt + 1 < tries:
                time.sleep(min(2 * (2 ** attempt), 20))
    raise RuntimeError(f"Portkey JSON call failed after {tries} tries ({model}): {last_err}")
