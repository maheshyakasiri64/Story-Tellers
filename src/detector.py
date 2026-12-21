"""Contradiction detection engine powered by Google Gemini via LlamaIndex.

Features:
  - Low-temperature JSON mode call via llama-index-llms-google-genai
  - Markdown code-fence stripping & JSON parsing
  - Pydantic schema validation with ONE corrective retry if invalid
  - Anti-hallucination filter: removes any scene ID not in the retrieved set
  - Simple disk-backed query cache (results/query_cache.json)
  - Graceful error handling: missing API key, rate limits (exponential backoff),
    empty retrieval results, network failures — never crashes the UI
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_index.core.schema import NodeWithScore
from pydantic import ValidationError

from src.config import (
    CACHE_PATH,
    GEMINI_MODEL,
    MAX_RETRIES,
    TEMPERATURE,
    get_gemini_api_key,
)
from src.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_retry_prompt,
    build_user_prompt,
)
from src.schemas import Contradiction, Report


@dataclass
class DetectionResult:
    """Full result bundle returned by detect_contradictions()."""

    report: Report
    raw_output: str
    json_valid_first_try: bool
    retried: bool = False
    from_cache: bool = False
    latency_seconds: float = 0.0
    hallucinated_ids_removed: list[str] = field(default_factory=list)
    error: str | None = None
    retrieved_scene_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pure helper functions (easy to unit-test in Phase 7 without API calls!)
# ---------------------------------------------------------------------------

def strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers and extract the JSON object."""
    cleaned = text.strip()

    # Remove leading/trailing markdown fenced block if present.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # If extra prose slipped outside the braces, slice from first '{' to last '}'.
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    return cleaned


def parse_and_validate_report(raw_text: str) -> Report:
    """Clean, parse JSON, and validate against the Pydantic Report schema."""
    cleaned = strip_code_fences(raw_text)
    data = json.loads(cleaned)
    return Report.model_validate(data)


def filter_hallucinated_scene_ids(
    report: Report,
    allowed_scene_ids: set[str],
) -> tuple[Report, list[str]]:
    """Reject any scene ID not present in the retrieved set (anti-hallucination).

    - Removes invalid scene IDs from each contradiction's scenes_involved list.
    - Drops a contradiction completely if zero valid scene IDs remain.
    Returns (cleaned_report, list_of_removed_ids).
    """
    allowed_upper = {s.strip().upper() for s in allowed_scene_ids}
    kept: list[Contradiction] = []
    removed: list[str] = []

    for item in report.contradictions:
        valid_ids = [sid for sid in item.scenes_involved if sid.upper() in allowed_upper]
        invalid_ids = [sid for sid in item.scenes_involved if sid.upper() not in allowed_upper]
        removed.extend(invalid_ids)

        if valid_ids:
            kept.append(item.model_copy(update={"scenes_involved": valid_ids}))

    return Report(contradictions=kept), removed


def format_nodes_for_prompt(nodes: list[NodeWithScore]) -> str:
    """Format retrieved nodes chronologically into a clean block for the LLM."""
    ordered = sorted(
        nodes,
        key=lambda n: (
            int((n.node.metadata or {}).get("episode", 0)),
            int((n.node.metadata or {}).get("scene_number", 0)),
        ),
    )
    blocks: list[str] = []
    for n in ordered:
        blocks.append(n.node.get_text().strip())
    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Simple disk-backed cache
# ---------------------------------------------------------------------------

def _make_cache_key(
    query: str,
    scene_ids: list[str],
    scenes_text_digest: str,
    model: str,
    output_language: str = "English",
    prompt_version: str = PROMPT_VERSION,
) -> str:
    payload = json.dumps(
        {
            "query": query.strip().lower(),
            "scenes": sorted(scene_ids),
            "content_hash": scenes_text_digest,
            "model": model,
            "language": output_language,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _load_cache(cache_path: Path = CACHE_PATH) -> dict[str, Any]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: dict[str, Any], cache_path: Path = CACHE_PATH) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        # Never fail a detection request just because caching couldn't write.
        pass


# ---------------------------------------------------------------------------
# Gemini LLM caller with exponential backoff
# ---------------------------------------------------------------------------

def _build_llm(api_key: str, model: str = GEMINI_MODEL, temperature: float = TEMPERATURE):
    from google.genai import types
    from llama_index.llms.google_genai import GoogleGenAI

    # Note: In llama-index-llms-google-genai==0.12.1, GoogleGenAI(system_prompt=...)
    # is not forwarded reliably on llm.complete(). We prepend SYSTEM_PROMPT directly
    # into the prompt text below so rules are always honored.
    return GoogleGenAI(
        model=model,
        api_key=api_key,
        generation_config=types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )


def _call_with_backoff(llm: Any, prompt: str, max_retries: int = MAX_RETRIES) -> str:
    """Call Gemini with exponential backoff on rate-limit or transient errors."""
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = llm.complete(prompt)
            return str(response.text or "")
        except Exception as exc:
            last_error = exc
            msg = str(exc).lower()
            is_transient = any(
                token in msg
                for token in ("429", "rate", "quota", "resource_exhausted", "503", "timeout", "unavailable")
            )
            if not is_transient or attempt == max_retries - 1:
                raise
            wait_seconds = 2 ** (attempt + 1)
            time.sleep(wait_seconds)
    raise last_error or RuntimeError("Gemini call failed unexpectedly.")


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def detect_contradictions(
    query: str,
    nodes: list[NodeWithScore],
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    temperature: float = TEMPERATURE,
    output_language: str = "English",
    use_cache: bool = True,
    cache_path: Path = CACHE_PATH,
) -> DetectionResult:
    """Analyze retrieved script scenes for contradictions and return validated JSON."""
    start_time = time.perf_counter()
    scene_ids = [str((n.node.metadata or {}).get("scene_id", "")).upper() for n in nodes]
    scene_ids = [sid for sid in scene_ids if sid]

    if not nodes:
        return DetectionResult(
            report=Report(contradictions=[]),
            raw_output='{"contradictions": []}',
            json_valid_first_try=True,
            latency_seconds=round(time.perf_counter() - start_time, 3),
            error="No scenes matched your query and filters. Try broadening the search.",
            retrieved_scene_ids=[],
        )

    formatted_scenes = format_nodes_for_prompt(nodes)
    scenes_digest = hashlib.sha256(formatted_scenes.encode("utf-8")).hexdigest()[:16]
    cache_key = _make_cache_key(query, scene_ids, scenes_digest, model, output_language)
    cache = _load_cache(cache_path) if use_cache else {}

    if use_cache and cache_key in cache:
        entry = cache[cache_key]
        try:
            report = Report.model_validate(entry["report"])
            return DetectionResult(
                report=report,
                raw_output=entry.get("raw_output", ""),
                json_valid_first_try=bool(entry.get("json_valid_first_try", True)),
                retried=bool(entry.get("retried", False)),
                from_cache=True,
                latency_seconds=round(time.perf_counter() - start_time, 3),
                hallucinated_ids_removed=entry.get("hallucinated_ids_removed", []),
                retrieved_scene_ids=scene_ids,
            )
        except Exception:
            # Corrupted cache entry — ignore and re-query Gemini.
            pass

    key = (api_key or get_gemini_api_key() or "").strip()
    if not key:
        return DetectionResult(
            report=Report(contradictions=[]),
            raw_output="",
            json_valid_first_try=False,
            latency_seconds=round(time.perf_counter() - start_time, 3),
            error=(
                "GEMINI_API_KEY is missing. Add it to script-continuity/.env "
                "(or Streamlit secrets) and try again."
            ),
            retrieved_scene_ids=scene_ids,
        )

    prompt = f"{SYSTEM_PROMPT}\n\n{build_user_prompt(query, formatted_scenes, output_language=output_language)}"

    try:
        llm = _build_llm(api_key=key, model=model, temperature=temperature)
        raw_output = _call_with_backoff(llm, prompt)
    except Exception as exc:
        return DetectionResult(
            report=Report(contradictions=[]),
            raw_output="",
            json_valid_first_try=False,
            latency_seconds=round(time.perf_counter() - start_time, 3),
            error=f"Gemini API request failed: {exc}",
            retrieved_scene_ids=scene_ids,
        )

    # First validation attempt
    json_valid_first_try = False
    retried = False
    report: Report | None = None
    first_error = ""

    try:
        report = parse_and_validate_report(raw_output)
        json_valid_first_try = True
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        first_error = str(exc)

    # Retry ONCE with corrective prompt if first attempt was invalid
    if report is None:
        retried = True
        try:
            retry_prompt = build_retry_prompt(prompt, raw_output, first_error)
            raw_output = _call_with_backoff(llm, retry_prompt)
            report = parse_and_validate_report(raw_output)
        except Exception as exc:
            return DetectionResult(
                report=Report(contradictions=[]),
                raw_output=raw_output,
                json_valid_first_try=False,
                retried=True,
                latency_seconds=round(time.perf_counter() - start_time, 3),
                error=f"Model output failed JSON validation after retry: {exc}",
                retrieved_scene_ids=scene_ids,
            )

    # Anti-hallucination check: reject any scene ID not in retrieved nodes
    cleaned_report, removed_ids = filter_hallucinated_scene_ids(report, set(scene_ids))
    elapsed = round(time.perf_counter() - start_time, 3)

    if use_cache:
        cache[cache_key] = {
            "report": cleaned_report.model_dump(),
            "raw_output": raw_output,
            "json_valid_first_try": json_valid_first_try,
            "retried": retried,
            "hallucinated_ids_removed": removed_ids,
        }
        _save_cache(cache, cache_path)

    return DetectionResult(
        report=cleaned_report,
        raw_output=raw_output,
        json_valid_first_try=json_valid_first_try,
        retried=retried,
        from_cache=False,
        latency_seconds=elapsed,
        hallucinated_ids_removed=removed_ids,
        retrieved_scene_ids=scene_ids,
    )
