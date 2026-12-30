"""Stateless callbacks and helpers for baris1's web search guardrails and errors."""

from __future__ import annotations

import datetime
import logging
import os
import re
from typing import Any

from google.adk.models.llm_response import LlmResponse
from google.genai import types

logger = logging.getLogger(__name__)

SEARCH_TOOL_NAME = "google_search_agent"
DEFAULT_MAX_SEARCH_CALLS_PER_TURN = 3

DUPLICATE_SEARCH_MESSAGE = (
    "You already ran this search this turn; answer from the results already returned."
)
BUDGET_REACHED_MESSAGE = (
    "Search budget reached for this turn; answer from the results already returned."
)
MODEL_ERROR_MESSAGE = (
    "I ran into a temporary issue generating a response. Please try again shortly."
)
TOOL_ERROR_MESSAGE = (
    "The search service is temporarily unavailable. Please try again shortly."
)

_NON_WORD_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


def current_utc_date() -> str:
    """Return the current UTC date formatted as YYYY-MM-DD."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


def get_max_search_calls_per_turn() -> int:
    """Read MAX_SEARCH_CALLS_PER_TURN from env (default 3, minimum 1)."""
    raw = os.getenv("MAX_SEARCH_CALLS_PER_TURN", str(DEFAULT_MAX_SEARCH_CALLS_PER_TURN))
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid MAX_SEARCH_CALLS_PER_TURN=%r; falling back to %d",
            raw,
            DEFAULT_MAX_SEARCH_CALLS_PER_TURN,
        )
        return DEFAULT_MAX_SEARCH_CALLS_PER_TURN
    return max(1, value)


def normalize_query(query: str) -> str:
    """Normalize a search query for duplicate detection (case, punctuation, spaces)."""
    lowered = query.lower().strip()
    no_punct = _NON_WORD_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def _search_budget_state_key(invocation_id: str) -> str:
    return f"search_budget:{invocation_id}"


def before_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
) -> dict[str, str] | None:
    """Enforce per-turn search budget and duplicate-query blocking without rewriting args.

    Never overwrites args["request"] with the raw user query so root_agent can
    pass standalone queries verbatim and resolve multi-turn pronouns from history.
    """
    if getattr(tool, "name", None) != SEARCH_TOOL_NAME:
        return None

    raw_request = str(args.get("request") or "")
    normalized = normalize_query(raw_request)
    if not normalized:
        return None

    invocation_id = str(getattr(tool_context, "invocation_id", None) or "default")
    state = tool_context.state
    state_key = _search_budget_state_key(invocation_id)

    entry = state.get(state_key)
    if isinstance(entry, dict):
        seen_queries = list(entry.get("queries", []))
        call_count = int(entry.get("count", len(seen_queries)))
    else:
        seen_queries = []
        call_count = 0

    if normalized in seen_queries:
        logger.info(
            "Blocked duplicate search call (invocation_id=%s, count=%d)",
            invocation_id,
            call_count,
        )
        return {"result": DUPLICATE_SEARCH_MESSAGE}

    max_calls = get_max_search_calls_per_turn()
    if call_count >= max_calls:
        logger.info(
            "Blocked search call over budget (invocation_id=%s, count=%d, max=%d)",
            invocation_id,
            call_count,
            max_calls,
        )
        return {"result": BUDGET_REACHED_MESSAGE}

    seen_queries.append(normalized)
    # Reassign the key so ADK session state delta tracking records the update.
    state[state_key] = {
        "queries": seen_queries,
        "count": call_count + 1,
    }
    return None


def _extract_grounding_counts(metadata: Any) -> tuple[int, int, bool]:
    """Return (web_search_queries_count, grounding_chunks_count, has_search_entry_point)."""
    if metadata is None:
        return 0, 0, False

    if isinstance(metadata, dict):
        queries = metadata.get("web_search_queries") or metadata.get("webSearchQueries") or []
        chunks = metadata.get("grounding_chunks") or metadata.get("groundingChunks") or []
        entry_point = metadata.get("search_entry_point") or metadata.get("searchEntryPoint")
    else:
        queries = getattr(metadata, "web_search_queries", None) or []
        chunks = getattr(metadata, "grounding_chunks", None) or []
        entry_point = getattr(metadata, "search_entry_point", None)

    return len(queries), len(chunks), bool(entry_point)


def after_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
    tool_response: Any,
) -> dict[str, Any] | None:
    """Log web_search_queries and grounding_chunks counts for cost visibility."""
    if getattr(tool, "name", None) != SEARCH_TOOL_NAME:
        return None

    state = getattr(tool_context, "state", None)
    metadata = state.get("temp:_adk_grounding_metadata") if state is not None else None
    queries_count, chunks_count, has_entry_point = _extract_grounding_counts(metadata)

    logger.info(
        "google_search_agent grounding stats: web_search_queries=%d grounding_chunks=%d has_search_entry_point=%s",
        queries_count,
        chunks_count,
        has_entry_point,
    )
    # Return None so the grounded pass-through response is forwarded unchanged.
    return None


def on_model_error_callback(
    callback_context: Any,
    llm_request: Any,
    error: Exception,
) -> LlmResponse:
    """Degrade gracefully if the upstream LLM provider fails or times out."""
    agent_name = getattr(callback_context, "agent_name", "baris1")
    logger.warning(
        "Model error in agent=%s: %s: %s",
        agent_name,
        type(error).__name__,
        error,
    )
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=MODEL_ERROR_MESSAGE)],
        )
    )


def on_tool_error_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
    error: Exception,
) -> dict[str, str]:
    """Degrade gracefully if a tool call fails or times out."""
    tool_name = getattr(tool, "name", "unknown")
    logger.warning(
        "Tool error in tool=%s: %s: %s",
        tool_name,
        type(error).__name__,
        error,
    )
    return {"error": TOOL_ERROR_MESSAGE}
