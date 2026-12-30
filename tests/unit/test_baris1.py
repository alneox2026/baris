"""Unit tests for baris1 agent wiring, callbacks, and environment configuration."""

from __future__ import annotations

import datetime
import logging
from types import SimpleNamespace

from google.adk.models import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

from app.agent import (
    app,
    build_google_search_agent,
    build_root_agent,
    build_root_instruction,
    build_search_client_kwargs,
    build_search_instruction,
    resolve_main_model,
    root_agent,
)
from app.tools import (
    BUDGET_REACHED_MESSAGE,
    DUPLICATE_SEARCH_MESSAGE,
    MODEL_ERROR_MESSAGE,
    SEARCH_TOOL_NAME,
    TOOL_ERROR_MESSAGE,
    after_tool_callback,
    before_tool_callback,
    normalize_query,
    on_model_error_callback,
    on_tool_error_callback,
)


def _get_search_tool(agent) -> AgentTool:
    tools = [t for t in agent.tools if isinstance(t, AgentTool)]
    assert len(tools) == 1
    return tools[0]


def test_root_agent_exports_and_model_wiring():
    assert root_agent.name == "baris1"
    assert app.name == "app"
    assert app.root_agent is root_agent
    assert isinstance(root_agent.model, LiteLlm)
    assert root_agent.model.model == "openai/responses/gpt-6-luna"
    assert root_agent.model._additional_args["timeout"] > 0
    assert root_agent.model._additional_args["num_retries"] >= 0
    # In google-adk 2.17.1, passing generate_content_config=None normalizes to
    # an empty GenerateContentConfig() with no http_options or thinking_config.
    assert (
        root_agent.generate_content_config is None
        or root_agent.generate_content_config.model_dump(exclude_none=True) == {}
    )
    assert root_agent.static_instruction is None
    assert google_search not in root_agent.tools


def test_resolve_main_model_uses_responses_api_prefix():
    assert resolve_main_model("gpt-6-luna") == "openai/responses/gpt-6-luna"
    assert resolve_main_model("openai/gpt-6-luna") == "openai/responses/gpt-6-luna"
    assert (
        resolve_main_model("openai/responses/gpt-6-luna")
        == "openai/responses/gpt-6-luna"
    )
    assert resolve_main_model("responses/gpt-6-luna") == "openai/responses/gpt-6-luna"


def test_search_agent_tool_flags_and_config(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    agent = build_root_agent()
    search_tool = _get_search_tool(agent)
    assert isinstance(search_tool, AgentTool)
    assert search_tool.name == SEARCH_TOOL_NAME
    assert search_tool.skip_summarization is True
    assert search_tool.propagate_grounding_metadata is True

    sub_agent = search_tool.agent
    assert sub_agent.name == "google_search_agent"
    assert sub_agent.static_instruction is None
    assert isinstance(sub_agent.model, Gemini)
    assert sub_agent.model.client_kwargs is None
    assert sub_agent.model.retry_options is not None
    assert sub_agent.model.retry_options.attempts >= 1
    assert sub_agent.generate_content_config is not None
    assert sub_agent.generate_content_config.http_options.timeout > 0
    assert (
        sub_agent.generate_content_config.thinking_config.thinking_level
        == types.ThinkingLevel.LOW
    )
    assert google_search in sub_agent.tools


def test_search_client_kwargs_conditional(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("SEARCH_LOCATION", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    assert build_search_client_kwargs() is None

    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    assert build_search_client_kwargs() == {"location": "global"}

    monkeypatch.setenv("SEARCH_LOCATION", "us-central1")
    assert build_search_client_kwargs() == {"location": "us-central1"}

    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.delenv("SEARCH_LOCATION", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    sub_agent = build_google_search_agent()
    assert sub_agent.model.client_kwargs == {"location": "global"}


def test_dynamic_utc_date_line_one_and_identity_rules():
    today_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")

    root_text = build_root_instruction()
    root_lines = root_text.splitlines()
    assert root_lines[0] == f"Current UTC date: {today_utc}"
    assert "baris1" in root_text
    assert "Do NOT introduce yourself as ChatGPT." in root_text
    assert "Route live queries" in root_text
    assert "google_search_agent" in root_text

    search_text = build_search_instruction()
    search_lines = search_text.splitlines()
    assert search_lines[0] == f"Current UTC date: {today_utc}"
    assert "Answer the user's question directly, accurately, and concisely using Google Search." in search_text


def test_before_tool_callback_enforces_dedup_and_budget_without_mutating_request(monkeypatch):
    monkeypatch.setenv("MAX_SEARCH_CALLS_PER_TURN", "2")
    tool = SimpleNamespace(name=SEARCH_TOOL_NAME)
    ctx = SimpleNamespace(invocation_id="inv-1", state={})

    # First call proceeds and args["request"] is untouched.
    args1 = {"request": "What is the pricing of Product X?"}
    assert before_tool_callback(tool, args1, ctx) is None
    assert args1["request"] == "What is the pricing of Product X?"

    # Normalized duplicate (case, whitespace, punctuation) is blocked.
    args_dup = {"request": "  what is the pricing of product x   "}
    dup_resp = before_tool_callback(tool, args_dup, ctx)
    assert dup_resp == {"result": DUPLICATE_SEARCH_MESSAGE}
    assert args_dup["request"] == "  what is the pricing of product x   "

    # Second distinct query proceeds.
    args2 = {"request": "Product X release date"}
    assert before_tool_callback(tool, args2, ctx) is None
    assert args2["request"] == "Product X release date"

    # Third distinct query hits the per-turn ceiling.
    args3 = {"request": "Product X competitors"}
    budget_resp = before_tool_callback(tool, args3, ctx)
    assert budget_resp == {"result": BUDGET_REACHED_MESSAGE}

    # A new invocation_id gets a fresh budget.
    ctx_new = SimpleNamespace(invocation_id="inv-2", state=ctx.state)
    assert before_tool_callback(tool, {"request": "Product X competitors"}, ctx_new) is None

    # normalize_query sanity check.
    assert normalize_query("Hello,  World!!") == "hello world"


def test_after_tool_callback_logs_grounding_counts_and_preserves_response(caplog):
    tool = SimpleNamespace(name=SEARCH_TOOL_NAME)
    ctx = SimpleNamespace(
        state={
            "temp:_adk_grounding_metadata": {
                "web_search_queries": ["q1", "q2"],
                "grounding_chunks": [{"web": {"uri": "https://example.com/a"}}],
                "search_entry_point": {"rendered_content": "<div>search</div>"},
            }
        }
    )
    with caplog.at_level(logging.INFO):
        result = after_tool_callback(tool, {"request": "q1"}, ctx, {"result": "ok"})
    assert result is None
    assert "web_search_queries=2" in caplog.text
    assert "grounding_chunks=1" in caplog.text


def test_error_callbacks_degrade_gracefully():
    ctx = SimpleNamespace(agent_name="baris1")
    model_resp = on_model_error_callback(ctx, None, RuntimeError("upstream timeout"))
    assert model_resp.content is not None
    assert model_resp.content.parts[0].text == MODEL_ERROR_MESSAGE

    tool = SimpleNamespace(name=SEARCH_TOOL_NAME)
    tool_resp = on_tool_error_callback(tool, {"request": "x"}, ctx, TimeoutError("boom"))
    assert tool_resp == {"error": TOOL_ERROR_MESSAGE}
