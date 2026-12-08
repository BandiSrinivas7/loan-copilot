"""Optional LLM (any OpenAI-compatible endpoint, e.g. a local Ollama). Off by default.

Output is accepted only if every number and clause id in it already appears in the
supplied context. This limits invented facts; it does not prove the wording is correct.
"""
import logging
import os
import re

import httpx

log = logging.getLogger(__name__)
CLAUSE = re.compile(r"[A-Z]{2}-\d+\.\d+")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> set:
    return {float(n) for n in NUMBER.findall(CLAUSE.sub(" ", text).replace(",", ""))}


def is_grounded(output: str, allowed: str) -> bool:
    cited = set(CLAUSE.findall(output))
    return cited <= set(CLAUSE.findall(allowed)) and _numbers(output) <= _numbers(allowed)


def grounded(system: str, user: str, allowed: str):
    """Return LLM text, or None so the caller uses its deterministic fallback."""
    base = os.getenv("LLM_BASE_URL")
    if not base:
        return None
    try:
        r = httpx.post(
            base.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'none')}"},
            json={"model": os.getenv("LLM_MODEL", "llama3.1"), "temperature": 0,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=60)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        log.warning("LLM call failed: %s", type(exc).__name__)
        return None
    if not text or not is_grounded(text, allowed):
        log.warning("LLM output rejected by grounding check")
        return None
    return text
