# triz-ai

[![PyPI](https://img.shields.io/pypi/v/triz-ai.svg)](https://pypi.org/project/triz-ai/)
[![Tests](https://github.com/flyersworder/triz-ai/actions/workflows/ci-and-publish.yml/badge.svg)](https://github.com/flyersworder/triz-ai/actions/workflows/ci-and-publish.yml)
[![License](https://img.shields.io/pypi/l/triz-ai.svg)](https://github.com/flyersworder/triz-ai/blob/main/LICENSE)
[![Python Versions](https://img.shields.io/pypi/pyversions/triz-ai.svg)](https://pypi.org/project/triz-ai/)

AI-powered TRIZ innovation engine — analyze technical problems, classify patents, and discover new inventive principles.

## What is this?

`triz-ai` combines [TRIZ](https://en.wikipedia.org/wiki/TRIZ) (Theory of Inventive Problem Solving) with AI, web search and optional patent data. It goes beyond static TRIZ tools by using AI to discover candidate new principles from modern patents, continuing Altshuller's original work.

- **No patent database needed** — in [blind tests](#do-i-need-a-patent-database) on 60 problems, adding 2,000 patents did not make suggestions more useful
- **Optional patent search** — if you ingest patents, it finds relevant ones using both vector similarity and TRIZ principle/contradiction matching
- **Solution directions** — generates concrete, actionable solution approaches, not just abstract principles
- **50 engineering parameters** — extends Altshuller's 39 with modern domains (security, sustainability, scalability, etc.)
- **Self-evolving** — learns from web search results during analysis; discovers candidate new principles from usage patterns and patents
- **Provider-agnostic** — works with OpenRouter, Ollama, Anthropic, OpenAI, and 100+ providers via litellm
- **Pluggable storage** — local SQLite by default; swap to Postgres, DynamoDB, etc. via the `PatentRepository` protocol
- **Zero infrastructure** — works out of the box with local SQLite + built-in vector search

## Installation

```bash
# With a self-hosted litellm gateway or OpenAI-compatible endpoint:
pip install triz-ai

# For direct access to any provider (OpenRouter, Anthropic, Google, Ollama, etc.):
pip install triz-ai[litellm]
```

Or for development:

```bash
# Requires Python 3.12+ and uv
uv sync
```

Set up your LLM provider:

```bash
# Option 1: Direct provider access (requires litellm extra)
export OPENROUTER_API_KEY="your-key"

# Option 2: Self-hosted litellm gateway (no extra needed)
# Set api_base in ~/.triz-ai/config.yaml:
#   llm:
#     api_base: http://your-litellm-gateway:4000
```

Or use a `.env` file: `echo 'OPENROUTER_API_KEY=your-key' > .env`

## Quick Start

```bash
# Analyze a problem — auto-classifies and routes to the best TRIZ tool
triz-ai analyze "How to increase SiC MOSFET switching speed without increasing EMI"
# → Routes to: technical contradiction analysis

triz-ai analyze "The solder joint must be rigid for reliability but flexible for thermal cycling"
# → Routes to: physical contradiction analysis

triz-ai analyze "How to detect delamination without adding sensors"
# → Routes to: Su-Field analysis

triz-ai analyze "The adhesive layer damages the silicon die during thermal cycling"
# → Routes to: function analysis

triz-ai analyze "Reduce the BOM cost of this gate driver circuit"
# → Routes to: trimming analysis

triz-ai analyze "What is the next generation of SiC packaging technology?"
# → Routes to: trends analysis

# Deep ARIZ-85C analysis (experimental, see below) — reformulates, runs multiple tools, verifies against IFR
triz-ai analyze "How to increase SiC MOSFET switching speed without increasing EMI" --deep

# Deep with a reasoning model for reformulation/synthesis, cheaper model for pipelines
triz-ai analyze "problem" --deep \
  --model "openrouter/deepseek/deepseek-v4.1-flash-1214" \
  --deep-model "openrouter/deepseek/deepseek-r1-0528" \
  --reasoning-effort high

# Force a specific method
triz-ai analyze "How to detect delamination" --method su-field

# Optional: add your own patent data
triz-ai ingest data/patents/battery_patents.json

# After changing the embedding model: rebuild vectors, keep all other data
triz-ai reembed

# Discover underused principles in a domain
triz-ai discover --domain "battery technology"

# Run evolution pipeline to find candidate new principles
triz-ai evolve
triz-ai evolve --review  # interactive accept/reject

# Consolidate web search observations into matrix data
triz-ai consolidate

# View matrix statistics
triz-ai matrix stats
```

## Practical or inventive ideas?

`analyze` gives you both, in two labelled groups. `--ideas` picks one of them:

| `--ideas` | What you get | Time with the default model |
|---|---|---|
| `practical` | What an experienced engineer would suggest. It comes from a plain prompt, **without TRIZ**. | about 10 s |
| `inventive` | Unusual ideas from TRIZ. A second step replaces ideas that would not work or that repeat a practical one. | 20-110 s |
| `both` (default) | Both groups, made at the same time | 20-110 s |

**Why two groups?** We compared the two kinds on problems about batteries and power electronics. Each one is better at something else:

| Which answer won? (three AI judges) | Inventive | Practical | Tie |
|---|---|---|---|
| More novel | 24 | 2 | 4 |
| More useful | 3 | 17 | 10 |

That test covered technical contradictions. We then checked the ideas of all six methods on 30 new problems from many fields:

| Two AI judges agree that an inventive idea... | Result |
|---|---|
| repeats a practical one | 1 of 90 |
| does not address the problem | 0 of 90 |
| has a clear technical error | 4 of 90 |

The inventive group was more novel for 28 of the 30 problems. So the ideas are worth exploring, but check them before you build on them.

A stronger model also helps a lot: with `--model openrouter/anthropic/claude-sonnet-5.6`, inventive ideas were better for 59 of 60 problems, at about 1 cent per answer (tested before the check was added). All judges are AI models, and no engineer has reviewed the ideas. The data, scripts and limits are in [method-test](https://github.com/flyersworder/triz-ai/tree/main/experiments/method-test) and [quality-test](https://github.com/flyersworder/triz-ai/tree/main/experiments/quality-test).

In Python, use `route(problem, client, ideas="both")`. Each entry of `solution_directions` has a `kind`: `"inventive"` or `"practical"`, inventive ones first. Results of [search-stage tools](#research-tools-programmatic-api) and patents reach only the inventive ideas. Text from context-stage tools reaches both.

## Do I need a patent database?

**No, not for `analyze`.** We compared answers on 60 problems about batteries and power electronics, with 2,000 patents per field. Three AI judges picked the more useful answer with mentions of the sources removed:

| Comparison | First won | Second won | Tie |
|---|---|---|---|
| No evidence vs patents | 24 | 13 | 23 |
| No evidence vs web search | 12 | 23 | 24 |
| Patents vs web search | 12 | 23 | 24 |
| Both vs web search | 25 | 19 | 15 |

Patents lost to both no evidence and web search, and added no clear benefit to web search. Web search won more often, but all of these differences could still be chance. See the [method, all results and limits](https://github.com/flyersworder/triz-ai/blob/main/docs/patents-vs-web-search.md).

So you can use `analyze` without either. If you want it to consider current information, start with web search: it needs no database and is not limited to one field.

The command line has no built-in web search. In Python, pass one as a [research tool](#research-tools-programmatic-api). This example uses OpenRouter with your existing key, at about half a cent per search:

```python
import os

from openai import OpenAI
from triz_ai import ResearchTool
from triz_ai.engine.router import route
from triz_ai.llm.client import LLMClient

openrouter = OpenAI(
    base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]
)


def search_web(query, context):
    response = openrouter.chat.completions.create(
        model="deepseek/deepseek-v4.1-flash-1214",
        messages=[
            {"role": "user", "content": f"Search the web for: {query}\nThen reply with OK."}
        ],
        tools=[
            {
                "type": "openrouter:web_search",
                "parameters": {"engine": "parallel", "max_results": 5},
            }
        ],
    )
    pages = [a.url_citation for a in response.choices[0].message.annotations or []]
    return [{"title": p.title, "abstract": p.content, "url": p.url} for p in pages]


web = ResearchTool(name="web", description="General web search", fn=search_web)
result = route(
    "How to increase SiC MOSFET switching speed without increasing EMI",
    LLMClient(),
    research_tools=[web],
)
for direction in result.solution_directions:
    print(direction["title"], "-", direction["description"])
```

Web search sends your problem to an outside provider, so use one that is approved for confidential work.

A patent database is still useful for `discover`, `evolve` and novelty checks (`evaluate()` in Python), and it refines the contradiction matrix. The test did not cover these.

## Commands

| Command | Description |
|---------|-------------|
| `analyze` | Auto-routes to the best TRIZ tool (6 methods); `--method` to force one; `--ideas` for practical or inventive ideas only; `--deep` for full ARIZ-85C |
| `consolidate` | Consolidate web search observations into matrix data and candidate principles |
| `discover` | Find underused principles in a domain and generate patent-grounded ideas |
| `evolve` | Discover candidate new TRIZ principles (`--parameters` for parameters) |
| `ingest` | Ingest and auto-classify patents from .txt, .pdf, or .json files |
| `init` | Reset the patent database (only needed with `--force`) |
| `matrix seed` | LLM-seed missing matrix cells for params 40-50 (power-user) |
| `matrix stats` | Show matrix fill rate and patent observation statistics |

### Analysis Methods

| Method | When to use |
|--------|-------------|
| `technical-contradiction` | Improving X worsens Y |
| `physical-contradiction` | A part must be both A and B |
| `su-field` | Detection/measurement problems |
| `function-analysis` | A component causes harm |
| `trimming` | Simplify / reduce cost |
| `trends` | Where is this technology going? |

All commands support `--format text|json|markdown` and `--model` to override the LLM model.

### Deep ARIZ-85C Analysis (experimental)

> With the default model, `--deep` gave less useful ideas than the normal mode in our test (it won 4 of 20 problems and lost 14) and no more novel ones (9 to 9). It takes about 3 minutes. We did not test it with a stronger `--deep-model`.

Use `--deep` for a full 3-pass analysis that reformulates the problem, runs multiple TRIZ tools in parallel, and verifies solutions against the Ideal Final Result:

```bash
# Basic deep analysis
triz-ai analyze "problem" --deep

# Use a reasoning model for reformulation/synthesis, cheaper model for pipelines
triz-ai analyze "problem" --deep \
  --deep-model "openrouter/deepseek/deepseek-r1-0528" \
  --reasoning-effort high

# Mix models: cheap for Pass 2 pipelines, reasoning for Passes 1 & 3
triz-ai analyze "problem" --deep \
  --model "openrouter/deepseek/deepseek-v4.1-flash-1214" \
  --deep-model "openrouter/anthropic/claude-sonnet-5.5" \
  --reasoning-effort medium
```

| Flag | Affects | Purpose |
|------|---------|---------|
| `--model` | Pass 2 (pipelines) + fallback | Base model for parallel tool research |
| `--deep-model` | Pass 1 & 3 | Reasoning model for reformulation + synthesis |
| `--reasoning-effort` | Pass 1 & 3 | `low`/`medium`/`high` — litellm translates across providers |

## Research Tools (Programmatic API)

Research tools can participate in three pipeline stages: **context** (before LLM extraction), **search** (during patent search), and **enrichment** (after solution generation):

```python
from triz_ai import ResearchTool
from triz_ai.engine.router import route
from triz_ai.llm.client import LLMClient

# Search-only tool (default, backward compatible)
google_patents = ResearchTool(
    name="google_patents",
    description="Search Google Patents for prior art. Best for recent filings.",
    fn=lambda query, ctx: [  # ctx includes {"stage": "search", ...}
        {"title": f"Patent about {query}", "abstract": "...", "url": "..."}
    ],
)

# Multi-stage tool: provides context before analysis + enrichment after
web_search = ResearchTool(
    name="web_search",
    description="General web search for domain knowledge and feasibility data.",
    fn=lambda query, ctx: (
        [{"content": f"Domain context for: {query}"}]
        if ctx["stage"] == "context"
        else [{"title": "Feasibility note", "content": "..."}]
    ),
    stages=["context", "enrichment"],
)

# Normal mode: all tools run automatically at their declared stages
result = route("battery energy density", LLMClient(), research_tools=[google_patents, web_search])
# result.enrichment contains enrichment-stage results

# Deep mode: LLM selects which tools to use
from triz_ai.engine.ariz import orchestrate_deep

result = orchestrate_deep(
    "battery problem", LLMClient(), store=None, research_tools=[google_patents, web_search]
)
```

Each tool's `fn(query, context)` receives a search query and a context dict with `{"stage": str}` plus stage-specific data. Return format depends on stage:
- **context**: `[{"content": "..."}]` — text prepended to problem description
- **search**: `[{"title": "...", "abstract": "..."}]` — patent-like results (optional: `"id"`, `"assignee"`, `"filing_date"`, `"url"`, `"matched_principles"`)
- **enrichment**: `[{"title": "...", "content": "..."}]` — stored in `AnalysisResult.enrichment`

## Project Structure

```
src/triz_ai/
  cli.py              # Typer CLI entry point
  config.py            # Config loading (--config / TRIZ_AI_CONFIG / ~/.triz-ai/config.yaml)
  data/                # TRIZ JSON data (principles, parameters, matrix, separation, solutions, trends)
  knowledge/           # Loaders for all TRIZ knowledge data
  engine/              # analyzer, router, ariz orchestrator, 5 pipelines, classifier, generator, evaluator
  patents/             # PatentRepository protocol + SQLite default, vector search, ingestion
  evolution/           # Candidate principle & parameter discovery, review, and self-evolution
  llm/                 # litellm wrapper with pydantic validation
tests/                 # 227 unit tests
```

## Configuration

Config is loaded from (highest priority first):

1. `--config` CLI flag — `triz-ai --config /path/to/config.yaml analyze "..."`
2. `TRIZ_AI_CONFIG` environment variable — `export TRIZ_AI_CONFIG=/app/config.yaml`
3. `~/.triz-ai/config.yaml` (default)

Example:

```yaml
llm:
  default_model: openrouter/deepseek/deepseek-v4.1-flash-1214
  classify_model: openrouter/deepseek/deepseek-v4.1-flash-1214
  # router_model: null           # model for problem classification (defaults to classify_model)
  # deep_model: null             # model for ARIZ deep passes 1 & 3 (defaults to default_model)
  # reasoning_effort: null       # low/medium/high for reasoning models in deep mode
  request_timeout: 120           # seconds, PER ATTEMPT (see note below)
  deep_request_timeout: 600      # seconds; --deep passes 1 & 3 run much longer
  deep_max_output_tokens: 32768  # output budget for --deep passes 1 & 3
  max_retries: 1                 # retries per completion

embeddings:
  model: openrouter/qwen/qwen3-embedding-8b  # run `triz-ai reembed` after changing
  dimensions: 768
  request_timeout: 30            # seconds; kept low, litellm triples it internally
  max_distance: 0.96             # leave out patents farther than this (0-2, 2 keeps all);
                                 # set it yourself for other models, which have no default

database:
  path: ~/.triz-ai/patents.db

evolution:
  review_threshold: 0.7
  consolidation_interval: 25       # auto-consolidate every N analyses
  retention_days: 180              # prune consolidated observations after N days
  source_confidence_weight: 0.6    # web results confidence discount vs patents
```

### Timeouts

Every provider call is bounded, because litellm's own default is **6000 seconds** (100 minutes) — an unresponsive provider would otherwise hang the CLI rather than fail.

**`request_timeout` is per attempt, not per call.** The worst case for one completion is `request_timeout × (max_retries + 1)`, so the defaults above give roughly 240s before `analyze` gives up. Lower `request_timeout` if you would rather fail fast; raise it if you run deep mode against a slow reasoning model and see legitimate calls cut off.

If a model runs out of output budget mid-response you get a `TruncatedResponseError` naming the limit and the setting to raise, rather than a JSON parse error. Models that emit reasoning into the response body are the usual cause — they can spend the entire budget before any JSON appears.

**Deep mode gets its own, much larger bound.** `--deep` pass 3 verifies every candidate from every method in a single call and routinely runs 1-3 minutes (measured up to 283s). It uses `deep_request_timeout` rather than `request_timeout`, because the ordinary bound would cut it off mid-flight and force a retry — costing more wall clock than simply waiting.

`embeddings.request_timeout` is separate and much smaller on purpose: `litellm.embedding` retries about three times internally and offers no way to disable it, so its effective bound is roughly `request_timeout × 3`. Sharing a single 120s value would mean a ~390s embedding hang.

Any [litellm-supported model string](https://docs.litellm.ai/docs/providers) works — just change the model and set the corresponding API key.

> **Choose `classify_model` carefully — its failure mode is a hang, not an error.** Two independent things will stall every `analyze` call until the client timeout, surfacing as a misleading "provider may be slow or unreachable" message: a model that has quietly stopped serving (OpenRouter keeps listing models after they stop responding, so the catalogue is not a liveness check), and a model that does not advertise `structured_outputs` (every call ships a strict `json_schema`, and an unsupporting model does not reject it — it just never answers). The default (`deepseek-v4.1-flash-1214`, $0.02/$0.10 per M tokens) is not free for this reason. To swap in a free model, confirm `structured_outputs` appears in its `supported_parameters` at <https://openrouter.ai/api/v1/models> and send it one live request before relying on it. `default_model` is the same model: OpenRouter withdrew the free tier of the previous default, `nemotron-3-super-120b-a12b:free`, in October 2026.

### Using a custom LLM gateway (e.g., company litellm proxy)

```yaml
llm:
  default_model: gpt-4o              # base model for analysis pipelines
  classify_model: gpt-4o-mini        # smaller model for patent classification during ingest
  deep_model: o3                     # reasoning model for ARIZ deep passes 1 & 3
  reasoning_effort: medium           # low/medium/high for the deep model
  api_base: https://llm-proxy.internal/v1
  api_key: your-proxy-token
  ssl_verify: false                # disable for corporate proxies with internal CA certs

embeddings:
  model: text-embedding-3-small
  dimensions: 768
  api_base: https://llm-proxy.internal/v1
  api_key: your-proxy-token
```

**The right model-name form depends on whether the `litellm` extra is installed.** The two backends disagree, so this is worth getting right before writing configs for a team:

| model name | `triz-ai[litellm]` | `triz-ai` (no extra) |
|------------|--------------------|----------------------|
| `gpt-4o` (a name litellm knows) | ✅ gateway gets `gpt-4o` | ✅ gateway gets `gpt-4o` |
| `openai/gpt-4o` | ✅ gateway gets `gpt-4o` (prefix stripped) | ❌ gateway gets `openai/gpt-4o` |
| `my-internal-llama` (custom) | ❌ `LLM Provider NOT provided` | ✅ gateway gets `my-internal-llama` |
| `openai/my-internal-llama` | ✅ gateway gets `my-internal-llama` | ❌ gateway gets `openai/my-internal-llama` |

Two rules follow:

- **If your gateway exposes standard model names** (`gpt-4o`, `text-embedding-3-small`), write them bare, as in the example above. That works on both installs.
- **If your gateway exposes custom names**, there is no single value that works on both. With the `litellm` extra you must write `openai/my-internal-llama` — litellm needs a provider prefix to route and strips it before sending. Without the extra you must write `my-internal-llama` bare, because the openai SDK sends the string verbatim and your gateway has no model called `openai/my-internal-llama`.

Since `triz-ai[litellm]` is the usual install, a gateway with custom model names generally wants the `openai/` prefix.

`api_key` accepts `${VAR}` interpolation, which is usually what you want for a gateway token: `api_key: ${LITELLM_MASTER_KEY}`. An unset variable fails at startup naming the field (`llm.api_key: environment variable LITELLM_MASTER_KEY is not set`) rather than surfacing later as an auth error.

Whatever you point `classify_model` at **must support structured outputs** — every call ships a strict `json_schema`, and a model without that support hangs instead of erroring. See [Timeouts](#timeouts).

### Environment variable interpolation

Config YAML values support shell-style `${VAR}` and `${VAR:-default}` substitution. Resolution happens once when the config file is first read, before pydantic validation. This is the recommended way to inject API keys in containerized deployments (Kubernetes Secrets, OpenShift, Docker Compose), where the YAML is baked into the image and secrets arrive as environment variables.

```yaml
llm:
  api_base: "${LITELLM_GATEWAY_URL:-https://openrouter.ai/api/v1}"
  api_key: "${LITELLM_MASTER_KEY}"

embeddings:
  api_base: "${LITELLM_GATEWAY_URL:-https://openrouter.ai/api/v1}"
  api_key: "${LITELLM_MASTER_KEY}"
```

Rules:

- `${VAR}` — fails at startup if `VAR` is unset or empty. Use this for required secrets so missing config breaks loudly instead of sending empty auth headers.
- `${VAR:-default}` — shell `:-` semantics: both unset and empty env vars fall back to `default`. Use for optional fields like `api_base` with a sensible production default.
- `${VAR:-}` — explicit opt-in for empty/unset; yields the empty string. Useful when a field is genuinely optional and an absent value is preferable to a non-empty default.
- `$$` — escape a literal `$`. For example, `$${FOO}` renders as the literal string `${FOO}`.
- Nested tokens (`${FOO_${BAR}}`) are not supported; compose in the shell before starting the process.

You can also override models per-command:

```bash
triz-ai ingest data/ --classify-model gpt-4o-mini
triz-ai analyze "problem" --deep --deep-model o3 --reasoning-effort high
```

## Development

```bash
uv sync                              # Install dependencies
uv run pytest                        # Run tests
uv run pre-commit install            # Install git hooks
uv run pre-commit install --hook-type pre-push
```

## License

MIT
