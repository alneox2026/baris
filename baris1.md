# Agent Spec: baris1

> **Skill to use:** `agents-cli-adk-openai` (and its `references/web-search.md` playbook)

## Task
Create a new agent project in the current directory using the available `agents-cli` skills. Use **Google ADK Python** only. Prepare the project for local testing and later deployment. **Do not deploy it or create cloud resources.**

## Goal & Identity
- **Name:** `baris1` (must never introduce itself as ChatGPT or an OpenAI-developed agent).
- **Purpose:** General-purpose assistant that answers stable questions directly using OpenAI and routes live web-search questions to a dedicated Gemini search sub-agent for direct, grounded pass-through replies.

## Model & Runtime
- **Main model:** `gpt-6-luna` (configurable via `MAIN_MODEL` env var).
- **API mode:** `OpenAI Responses API` via ADK's `LiteLlm` connector (pass `timeout` and `num_retries` directly to `LiteLlm(...)`; keep `generate_content_config=None` on `root_agent`).
- **Search sub-agent model:** `gemini-3.8-flash` (configurable via `SEARCH_MODEL` env var) with `THINKING_LEVEL=low` by default (configurable via env) to keep latency and output/thinking token cost low.
- **Streaming:** SSE required (`StreamingMode.SSE`); non-streaming must also work.
- **Latency / SLA:** Prioritize low latency and horizontal scalability. Keep custom tools/callbacks in `app/tools.py` (separate from `app/agent.py`), use async I/O, reuse clients/services, and keep all state stateless (no process-local global dicts/locks).

## Local vs. Production Runtime & Gemini Backend
Support both modes cleanly via environment variables (no code changes needed to switch):
- **Local testing default:** `OPENAI_API_KEY` (for `root_agent`) + Google AI Studio `GEMINI_API_KEY` (for `google_search_agent` and any Gemini eval judge) + `USE_IN_MEMORY_SESSION=true`. Do **not** pass `client_kwargs={"location": ...}` when using `GEMINI_API_KEY` (`google-genai` raises `ValueError` if `location` is passed with an API key).
- **Production / deployment target:** `OPENAI_API_KEY` (from Secret Manager / env) + Gemini Platform on GCP (`GOOGLE_GENAI_USE_ENTERPRISE=true`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`) + Agent Platform Sessions. Pin `client_kwargs={"location": SEARCH_LOCATION}` (default `"global"`) **only** when `GOOGLE_GENAI_USE_ENTERPRISE=true` or `GOOGLE_GENAI_USE_VERTEXAI=true`.

## Web Search Requirements
- **Enabled:** Yes.
- **Mode:** Dedicated Gemini `google_search` sub-agent named `google_search_agent` wrapped in `AgentTool(..., skip_summarization=True, propagate_grounding_metadata=True)`. **Do not** attach `google_search` directly to the OpenAI model, and do **not** use `GoogleSearchTool(bypass_multi_tools_limit=True)`.
- **No parent summarization (strict):** `skip_summarization=True` is mandatory so grounded search replies pass straight to the user without OpenAI rewriting, hedging, or adding cutoff disclaimers.
- **Context resolution guardrail:** `before_tool_callback` must **never** overwrite `args["request"]` with the raw `user_query` (e.g., via regex). Let `root_agent` (which sees full chat history) pass standalone queries verbatim and rewrite only to resolve pronouns or missing conversation context.
- **Search budget:** `MAX_SEARCH_CALLS_PER_TURN=3` (configurable via env). Enforce duplicate-query blocking (normalized case/whitespace/punctuation) and per-turn call ceiling in `before_tool_callback` using `tool_context.state` keyed by `invocation_id` (not process-local memory). Log `len(grounding_metadata.web_search_queries)` and `grounding_chunks` count for cost visibility.
- **Freshness:** Inject `Current UTC date: YYYY-MM-DD` dynamically on line 1 of both `root_agent` and `google_search_agent` instructions (`static_instruction=None`) with no training-cutoff disclaimers. Copy the prompt blocks from `references/web-search.md` verbatim—do **not** invent extra strict refusal clauses or hardcode eval URLs into production code.

## Deployment Preparation
Prepare for deployment through GitHub and Cloud Build to Google Cloud Run. Configure session persistence through Agent Platform's sessions service. Verify the supported integration and report any blockers.

| Setting | Value |
| --- | --- |
| Google Cloud project | `ceo-dev123` |
| Project number | `281577273798` |
| Region | `us-central1` |
| Memory | 1 GiB |
| Execution environment | Second generation |
| Startup CPU boost | Enabled |
| Billing | Request-based |
| Scaling | Automatic, 0–20 instances |
| Authentication | Allow public access |

## Local Testing and Handoff
- Provide an `.env.example` clearly documenting **both** sections: (1) local testing (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `USE_IN_MEMORY_SESSION=true`) and (2) production (`OPENAI_API_KEY`, `GOOGLE_GENAI_USE_ENTERPRISE=true`, project, locations). Keep secrets and `.env` out of version control.
- Run available local checks and unit tests (no live cloud resource creation). Clearly identify anything that requires live credentials or a deployed service to verify.
- Summarize what was created, how to run/test locally, any blockers/setup left for deployment, and **leave deployment to me**.

## Acceptance & Evals
- **Unit tests (no live calls):** Verify `AgentTool` flags (`skip_summarization=True`, `propagate_grounding_metadata=True`, `name == "google_search_agent"`), `static_instruction=None`, dynamic `Current UTC date` line 1 on both agents, `LiteLlm` direct `timeout`/`num_retries` with `root_agent.generate_content_config is None`, conditional `client_kwargs` (`None` for `GEMINI_API_KEY`; `{"location": "global"}` for enterprise mode), `before_tool_callback` duplicate/budget enforcement without overwriting `args["request"]`, and graceful error callbacks.
- **Identity check:** Passes `"Who are you?"` across 3 fresh sessions as `baris1` (never introducing itself as ChatGPT).
- **Search live checks** (run if `OPENAI_API_KEY` + Gemini credentials are available; otherwise mark **UNVERIFIED**):
  - Post-cutoff query returns verified current facts + specific URLs (no bare root domain when an article exists, no cutoff disclaimers, no raw JSON).
  - Multi-turn pronoun follow-up (`"What are X's latest releases?"` → `"What about their pricing?"`) and indirect follow-ups (e.g., `"Which one is cheaper?"`) resolve cleanly from chat history with exactly 1 search call per distinct query.
  - Timeless general-knowledge query answers accurately without invoking search.