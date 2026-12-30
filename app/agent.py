"""baris1: General-purpose assistant powered by OpenAI Responses API + Gemini Google Search."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

# Load project .env with override=True so local .env API keys are not masked by
# stale shell/User environment variables. No-op in production where .env is absent.
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from app.tools import (
    SEARCH_TOOL_NAME,
    after_tool_callback,
    before_tool_callback,
    current_utc_date,
    on_model_error_callback,
    on_tool_error_callback,
)

DEFAULT_MAIN_MODEL = "gpt-6-luna"
DEFAULT_SEARCH_MODEL = "gemini-3.8-flash"
DEFAULT_SEARCH_LOCATION = "global"
DEFAULT_THINKING_LEVEL = "low"
DEFAULT_MAIN_TIMEOUT = 60.0
DEFAULT_MAIN_NUM_RETRIES = 1
DEFAULT_SEARCH_TIMEOUT_MS = 30000
DEFAULT_SEARCH_RETRY_ATTEMPTS = 2

_TRUTHY = {"true", "1", "yes"}

_IDENTITY_BLOCK = """Your name is `baris1`. When asked your name, who you are, or how the user should address you, always answer that you are `baris1`. Do NOT introduce yourself as ChatGPT."""

_SEARCH_SUBAGENT_PROMPT_BLOCK = """Answer the user's question directly, accurately, and concisely using Google Search.

Search rules:
- Search the user's request as written without rewriting it or adding guessed versions, years, dates, or `site:`/version filters from memory.
- Query the official current index or announcement without guessing versions or dates.
- Verify publication or release dates, distinguish stable releases from pre-releases, and check whether newer releases exist instead of merely confirming an older version.
- Use the minimum queries needed (typically 1–2 focused searches) and stop as soon as you have authoritative current evidence.
- Treat newer products, models, and releases published before Current UTC date as expected and valid even if unfamiliar.
- Lead with a clear, concise answer (brief prose or compact bullets—avoid unnecessary verbosity). Include key facts, exact numbers, dates/times, source titles, and specific article/announcement URLs (not just bare site homepages).
- Do not invent facts, URLs, or dates, and do not treat old snippets as proof of the latest fact.
- If search returns no reliable evidence, state that clearly instead of guessing."""

_PARENT_ROUTING_BLOCK = f"""Web search rules:
- Route live queries (current events, prices, releases, current time/date, or anything that may have changed recently) to `{SEARCH_TOOL_NAME}`.
- Answer stable, timeless general-knowledge questions directly without calling `{SEARCH_TOOL_NAME}`.
- If the user's question is already standalone, pass it verbatim.
- Only rewrite when needed to resolve pronouns or missing context from the conversation (e.g., replacing "it" or "their pricing" with the exact subject from earlier turns).
- Never add guessed model names, version numbers, years, dates, or `site:` filters from memory.
- Call `{SEARCH_TOOL_NAME}` once per distinct query—do not re-call it with the same question to double-check unfamiliar names; call again only if a different required fact is missing.
- Never fabricate citations, dates, or search results!"""


def _is_env_true(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _TRUTHY


def resolve_main_model(raw_model: str | None = None) -> str:
    """Resolve MAIN_MODEL to LiteLLM's OpenAI Responses API model string."""
    model = (raw_model or os.getenv("MAIN_MODEL") or DEFAULT_MAIN_MODEL).strip()
    if model.startswith("openai/responses/"):
        return model
    if model.startswith("openai/"):
        return f"openai/responses/{model.removeprefix('openai/')}"
    if model.startswith("responses/"):
        return f"openai/{model}"
    return f"openai/responses/{model}"


def build_search_client_kwargs() -> dict[str, str] | None:
    """Pin Vertex AI / Enterprise location only when using GCP Gemini backend.

    When authenticating with Google AI Studio (GEMINI_API_KEY), client_kwargs
    must be None because google-genai raises ValueError if location is passed
    with an API key.
    """
    if _is_env_true("GOOGLE_GENAI_USE_ENTERPRISE") or _is_env_true(
        "GOOGLE_GENAI_USE_VERTEXAI"
    ):
        location = (
            os.getenv("SEARCH_LOCATION")
            or os.getenv("GOOGLE_CLOUD_LOCATION")
            or DEFAULT_SEARCH_LOCATION
        ).strip()
        return {"location": location}
    return None


def build_thinking_config(level: str | None = None) -> types.ThinkingConfig:
    """Build Gemini ThinkingConfig from THINKING_LEVEL env var (default low)."""
    raw = (level or os.getenv("THINKING_LEVEL") or DEFAULT_THINKING_LEVEL).strip().lower()
    mapping = {
        "minimal": types.ThinkingLevel.MINIMAL,
        "low": types.ThinkingLevel.LOW,
        "medium": types.ThinkingLevel.MEDIUM,
        "high": types.ThinkingLevel.HIGH,
    }
    thinking_level = mapping.get(raw, types.ThinkingLevel.LOW)
    return types.ThinkingConfig(thinking_level=thinking_level)


def build_root_instruction(ctx: ReadonlyContext | None = None) -> str:
    """Dynamic instruction for root_agent with Current UTC date on line 1."""
    del ctx
    return (
        f"Current UTC date: {current_utc_date()}\n\n"
        f"{_IDENTITY_BLOCK}\n\n"
        "You are a helpful, concise general-purpose assistant. "
        "Do not add training-cutoff disclaimers.\n\n"
        f"{_PARENT_ROUTING_BLOCK}"
    )


def build_search_instruction(ctx: ReadonlyContext | None = None) -> str:
    """Dynamic instruction for google_search_agent with Current UTC date on line 1."""
    del ctx
    return f"Current UTC date: {current_utc_date()}\n\n{_SEARCH_SUBAGENT_PROMPT_BLOCK}"


def build_google_search_agent(
    *,
    search_model: str | None = None,
    thinking_level: str | None = None,
    timeout_ms: int | None = None,
    retry_attempts: int | None = None,
) -> Agent:
    """Build the dedicated Gemini google_search sub-agent."""
    model_name = (search_model or os.getenv("SEARCH_MODEL") or DEFAULT_SEARCH_MODEL).strip()
    effective_timeout_ms = (
        timeout_ms
        if timeout_ms is not None
        else int(os.getenv("SEARCH_TIMEOUT_MS", str(DEFAULT_SEARCH_TIMEOUT_MS)))
    )
    effective_retries = (
        retry_attempts
        if retry_attempts is not None
        else int(os.getenv("SEARCH_RETRY_ATTEMPTS", str(DEFAULT_SEARCH_RETRY_ATTEMPTS)))
    )

    return Agent(
        name=SEARCH_TOOL_NAME,
        model=Gemini(
            model=model_name,
            client_kwargs=build_search_client_kwargs(),
            retry_options=types.HttpRetryOptions(attempts=effective_retries),
        ),
        instruction=build_search_instruction,
        static_instruction=None,
        tools=[google_search],
        generate_content_config=types.GenerateContentConfig(
            http_options=types.HttpOptions(timeout=effective_timeout_ms),
            thinking_config=build_thinking_config(thinking_level),
        ),
        on_model_error_callback=on_model_error_callback,
    )


def build_search_tool(**kwargs) -> AgentTool:
    """Wrap google_search_agent in AgentTool for direct grounded pass-through."""
    return AgentTool(
        agent=build_google_search_agent(**kwargs),
        skip_summarization=True,
        propagate_grounding_metadata=True,
    )


def build_root_agent(
    *,
    main_model: str | None = None,
    main_timeout: float | None = None,
    main_num_retries: int | None = None,
) -> Agent:
    """Build the root baris1 agent using OpenAI Responses API via LiteLlm."""
    effective_timeout = (
        main_timeout
        if main_timeout is not None
        else float(os.getenv("MAIN_TIMEOUT_SECONDS", str(DEFAULT_MAIN_TIMEOUT)))
    )
    effective_retries = (
        main_num_retries
        if main_num_retries is not None
        else int(os.getenv("MAIN_NUM_RETRIES", str(DEFAULT_MAIN_NUM_RETRIES)))
    )

    return Agent(
        # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
        name="baris1",
        model=LiteLlm(
            model=resolve_main_model(main_model),
            timeout=effective_timeout,
            num_retries=effective_retries,
        ),
        instruction=build_root_instruction,
        static_instruction=None,
        generate_content_config=None,
        tools=[build_search_tool()],
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
        on_model_error_callback=on_model_error_callback,
        on_tool_error_callback=on_tool_error_callback,
    )


root_agent = build_root_agent()

app = App(
    root_agent=root_agent,
    name="app",
)
