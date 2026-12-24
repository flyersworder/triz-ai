# CLAUDE.md

## Build & Development

```bash
uv sync                          # Install dependencies
uv run triz-ai <command>         # Run CLI
uv run pytest                    # Run all tests
uv run pytest tests/test_foo.py  # Run single test file
uv run pytest -k "test_name"    # Run single test by name
uvx ty check src/                # Type check
uv run pre-commit run --all-files  # Run all pre-commit hooks
```

## Architecture

`src/triz_ai/` modules: `cli.py` (Typer CLI) → `engine/router.py` (problem classifier + IFR + RCA + dispatch) → `engine/` (analyzer, physical, su_field, function_analysis, trimming, trends, classifier, generator, evaluator) → `llm/client.py` (openai SDK + optional litellm) → `patents/` (`PatentRepository` protocol + SQLite-backed `PatentStore` default, pluggable `VectorStore` protocol, ingestion, matrix observations) → `knowledge/` (TRIZ data from `src/triz_ai/data/*.json`, `matrix_builder.py` for LLM-seeding) → `evolution/` (candidate principle and parameter discovery).

### Pluggable Patent Repository

`patents/repository.py` defines a `PatentRepository` protocol (28 methods) covering patents, classifications, candidate principles/parameters, matrix observations, and self-evolution (search observations + meta tracking). `PatentStore` (SQLite-backed) is the default implementation. All engine/evolution consumers type-hint `PatentRepository`, not `PatentStore` — alternative backends (Postgres, DynamoDB, etc.) implement this protocol for full database portability. `cli.py` remains the concrete factory, creating `PatentStore()`.

### Pluggable Vector Database

`patents/vector.py` defines a `VectorStore` protocol with 4 methods (`init`, `insert`, `search`, `close`). Default `SqliteVecStore` wraps sqlite-vec. `PatentStore` accepts an optional `vector_store` parameter — if not provided, creates `SqliteVecStore` over the same db file; each class owns its own thread-local `sqlite3.Connection` so both are safe from multi-threaded callers (Flask/Gunicorn, `ThreadPoolExecutor`). Alternative backends (Chroma, Qdrant, pgvector) can be plugged via `PatentStore(vector_store=my_store)`. Hybrid scoring (TRIZ domain logic) stays in `PatentStore`.

### Multi-Tool Routing

`analyze` auto-classifies problems and routes to the best TRIZ pipeline:
- `technical_contradiction` → `analyzer.py` (improve X without worsening Y)
- `physical_contradiction` → `physical.py` (part must be A AND B)
- `su_field` → `su_field.py` (detection/measurement/interaction problems)
- `function_analysis` → `function_analysis.py` (harmful component interactions)
- `trimming` → `trimming.py` (simplification/cost reduction)
- `trends` → `trends.py` (technology evolution + system operator)

IFR is always formulated first. If classifier confidence < 0.4, RCA reformulates before re-routing. `--method` flag bypasses classifier. `--router-model` overrides classification model.

### No Deep Mode

`--deep` (ARIZ-85C, `engine/ariz.py`) was removed after 0.23.0. It took minutes and lost to the normal mode in usefulness (4 to 14 of 20 problems), and a simpler version did not clearly win either (`experiments/deep-test`). Before adding a slower mode again, show there that it beats the normal one. The old code is in the tag `v0.23.0`.

### Pluggable Research Tools (Stage-Aware)

`ResearchTool` dataclass (`tools.py`) lets developers pass research tools that run at specific pipeline stages. `fn` signature: `(query: str, context: dict) -> list[dict]`.

- **Three stages**: `"context"` (before LLM extraction), `"search"` (during patent search), `"enrichment"` (after solution generation). Default: `["search"]`.
- **Context stage**: Runs once in `route()` before dispatch. Returns `[{"content": "..."}]`, prepended to `problem_text`.
- **Search stage**: Runs in `search_patents()`, filtered by `"search"` stage. Results deduplicated by title, tagged with `source`. Returns `[{"title": "...", "abstract": "..."}]` (`content` is accepted for `abstract`).
- **Evidence in the solution prompt**: `_format_evidence()` in `llm/client.py` lets sources take turns (max 6 items, 1,000 characters each). Every method builds its prompt there. Text from tools is untrusted, so every field is shortened and kept on one line.
- **Enrichment stage**: Runs after `generate_solution_directions()` in each pipeline. Stored in `AnalysisResult.enrichment`. Returns `[{"title": "...", "content": "..."}]`.
- **`run_stage_tools()`**: Filters tools by stage, passes context dict; exported from `triz_ai` package.
- Tool failures are logged and skipped — they never block analysis
- No CLI changes; research tools are passed programmatically via `route(research_tools=[...])`

### Usage-Driven Self-Evolution

The system learns from web search results encountered during `analyze` calls. When research tools provide web results, they are captured as **search observations** in the database. These are periodically consolidated into matrix observations and candidate principles.

- **Collection**: Automatic — every `analyze` call with research tools stores web results as observations (zero latency cost, no LLM calls)
- **Consolidation triggers**: Automatic (every `consolidation_interval` analyses, default 25) or on-demand (`triz-ai consolidate`)
- **Consolidation pipeline**: LLM validates principle assignments → records `matrix_observations` (with `source_confidence_weight` discount, default 0.6) → clusters low-confidence observations for candidate principle discovery
- **Evidence rules**: `consolidate()` counts pages (by URL), not observations; accepts only principles that were recommended (for the classic matrix, the ones recommended now); credits a principle only to pages that support it. Observations whose validation fails stay unconsolidated for the next run. `ProviderUnavailableError` stops a run, and automatic runs start no new validation call after 120s, because they delay the analysis that triggered them.
- **Matrix row IDs**: web evidence uses `page:<hash of the URL>` for the classic matrix and `web:<hash>` for parameters 40-50. `get_matrix_observations()` ignores `ws:` rows from 0.21.0 and earlier, which counted pages several times, and `web:` rows of the classic matrix from 0.22.2 and earlier, which support principles of the wrong matrix; other `PatentRepository` backends should do the same.
- **Retention**: Consolidated observations are pruned after `retention_days` (default 180)
- **No patent DB required**: Self-evolution works from day one with just web search research tools
- **Config**: `evolution.consolidation_interval`, `evolution.retention_days`, `evolution.source_confidence_weight` in `~/.triz-ai/config.yaml`

## Key Constraints

- **6 TRIZ analysis methods** — technical contradiction, physical contradiction, Su-Field, function analysis, trimming, trends. Router auto-classifies; `--method` forces one.
- **50 engineering parameters** — IDs 1-39 are Altshuller's originals, 40-50 are modern extensions (inspired by Mann's Matrix 2010, but never compared with it). The matrix for 1-39 is the published classic one (1,248 filled cells, 234 blank on purpose): never edit or seed it, `tests/test_classic_matrix.py` pins it. Up to 0.22.2 most of its cells were wrong. The cells for 40-50 were written by an LLM (`details["ai_written_entry"]`), and 105 are empty. `common_principles()` fills cells without an entry up to 4, after observed principles (IDs in `details["common_principles"]`; not stored as recommendations for self-evolution). Cells for 40-50 can be LLM-seeded via `triz-ai matrix seed` and refined by patent observations over time. `lookup_with_observations()` merges both sources.
- **Contradiction matrix is asymmetric** — improving A worsening B ≠ improving B worsening A
- **Embedding dimension is 768** — after changing the embedding model or dimension, run `triz-ai reembed`. It rebuilds only the vectors; `init --force` would also delete classifications, observations and candidates
- **JSON structural reliability via strict schemas (0.18.0+).** `LLMClient._complete` requests `response_format={"type": "json_schema", strict: True}` and ships a strictified pydantic schema (via `_strictify_schema` — applies `additionalProperties: false`, expands `required` to all properties, strips `default` keys, recurses into `$defs`). The output shape is enforced server-side by the provider via LiteLLM's translation layer; loose `json_object` mode (pre-0.18.0) led to reproducible malformation on free models with deep schemas.
- **LLM responses validated via pydantic** — malformed → 1 retry with stricter prompt, then fail
- **Two kinds of ideas** — `route(ideas="both")` runs `LLMClient.practical_directions()` (plain prompt, no TRIZ) in a daemon thread next to the TRIZ pipeline and marks each direction with `kind`. Inventive ones come first. If one side fails, the other is kept (`suggestions_error`, `practical_error`). If the TRIZ analysis itself and the practical call fail, the TRIZ error is raised; if only writing ideas failed on both sides, the result has the analysis without ideas, and the CLI exits with 1. `method="plain_prompt"` means no TRIZ analysis, so it is not in `VALID_METHODS`. Pipelines know nothing about kinds. Enrichment tools run in `route()` after both sides, so pipelines get copies of the tools without that stage.
- **Ideas are checked in a second call** — `route()` runs `LLMClient.check_ideas(problem, ideas, avoid=practical ideas)` for all methods. It repairs or replaces ideas that would not work or that repeat a practical one (`details["ideas_checked"]`: missing = not run, `False` = failed, ideas kept; `details["ideas_compared"]`: whether practical ideas were there to compare with). Practical ideas are therefore also written for `ideas="inventive"`, but not shown. Fake clients in tests need a `check_ideas` that returns a `SolutionDirectionBatch`. Pipelines do not check. **Test changes of this prompt first** with `experiments/method-test` and `experiments/quality-test`: a variant that sounded better did worse.
- **Placeholder suggestions are dropped** — the schema accepts a description like "...", so `_with_text()` in `llm/client.py` removes suggestions with fewer than 20 letters or digits. If none is left, the model is asked once more. Use realistic descriptions in tests that go through `LLMClient`.
- **Auto-init** — `analyze` and other commands work without running `init` first; `init` is only needed with `--force` to reset the database
- **Hybrid patent search** — `analyze` (technical contradiction) uses `search_patents_hybrid()` which combines vector similarity with principle overlap bonus (0.3/principle, cap 0.6) and contradiction match bonus (0.4 exact, 0.2 partial). Other methods use vector-only search. Both drop patents beyond `embeddings.max_distance`; if unset, `PatentStore.default_max_distance` applies (0.96, measured for the default model with sqlite-vec; none for other models or vector stores). `evaluate()` ignores the cutoff, because it needs the distance of far patents.
- **No DB migrations** — schema changes require `triz-ai init --force`
- **Token budget** — only inject relevant matrix rows/principles into prompts, not full dataset. Parameters include descriptions for disambiguation.
- **TRIZ knowledge data** — `principles.json` and `parameters.json` (published numbers and names, pinned by `tests/test_triz_data.py`; the texts are our own, do not copy them from articles; a description contains its sub-principles, because the idea step gets nothing else), `separation_principles.json` (4 categories; Altshuller's table has 11, which these cover), `standard_solutions.json` (the published 76 with their numbers, in our own words: do not renumber or add any, `tests/test_standard_solutions.py` pins them; up to 0.23.0, 32 of 55 had the wrong number), `evolution_trends.json` (the 8 patterns of Zlotin and Zusman, not Altshuller's 8 laws; the stages of trends 2, 4, 5 and 8 follow published sequences, 3 and 7 mostly do, and those of 1 and 6 are our own summary, see `experiments/trends-test`)

## Release Workflow

- Version source: `pyproject.toml` and `CHANGELOG.md`. Feature additions → minor bump (0.15.0 → 0.16.0); bugfixes → patch bump. `uv.lock` regenerates on any version change — include it in the release commit.
- `gh release create vX.Y.Z --target main --title "..." --notes "..."` tags main and triggers `.github/workflows/ci-and-publish.yml` (test → publish). The publish job runs `uv build` + `pypa/gh-action-pypi-publish`.
- **PyPI uploads are irreversible** — a filename, once uploaded and later deleted, cannot be re-uploaded. Only create a release after the PR is merged, CI is green on main, and you've confirmed the user wants to publish.

## Timeouts and Retries

Every provider call is bounded. Without an explicit timeout litellm applies its own default of **6000 seconds (100 minutes)**, which is how a dead provider used to hang the CLI instead of failing (fixed after 0.19.0).

- `llm.request_timeout` (default **120s**) — per-attempt limit for completions. Generous on purpose: a call to a reasoning model can legitimately run long.
- `llm.max_retries` (default **1**) — provider-level retries per completion.
- `_SHORT_ANSWER_TOKENS` in `llm/client.py` (**8192**, fixed) — output budget for classification and validation. The answers are short, but reasoning counts too: at 1024, 7 of 10 patents and every validation failed. **Test token limits with the default models, since they reason before answering.** If a model rejects a budget as too large, `_complete` halves it until it is accepted (not below 1024).

**Output-budget overruns are detected explicitly.** `_complete` checks `finish_reason == "length"` and raises `TruncatedResponseError` naming the budget. Without that check the overrun reached `json.loads` — and because a model that reasons inside the content field spends the whole budget before emitting any JSON, the message was `Expecting value: line 1 column 1 (char 0)`, which points at malformed JSON rather than a token limit. `TruncatedResponseError` is in `_is_retryable`'s non-retryable set: the same budget overruns again.

- `embeddings.request_timeout` (default **30s**) — separate, and deliberately much smaller. See below.

**The timeout is per attempt, not per call.** Worst-case wall clock for one completion is `request_timeout * (max_retries + 1)` plus backoff — 240s at the defaults. Raising the timeout raises the hang proportionally.

**`litellm.embedding` retries ~3 times internally and there is no way to turn it off.** Verified against a black-hole server: `num_retries=0`, `max_retries=0`, and passing a pre-built `openai.OpenAI(max_retries=0)` client all produce the same ~3.25x multiple of the timeout. So the effective embedding bound is `embeddings.request_timeout * 3` (~98s at the default), which is why that value is separate from and far below `llm.request_timeout` — sharing one 120s value would have meant a 390s embedding hang, worse than the bug being fixed. `tests/test_request_timeout.py::test_embedding_retries_are_not_controllable` fails if a future litellm makes this controllable, at which point the default can be raised.

Note these compose with the *application-level* retry in `_complete` (one re-attempt with a stricter prompt on malformed JSON), so a pathological completion can reach roughly `2 * request_timeout * (max_retries + 1)`.

## Models

- Default LLM: `openrouter/deepseek/deepseek-v4.1-flash-1214` ($0.02/$0.10 per M tokens). **The date suffix matters:** on OpenRouter the plain `deepseek-v4.1-flash` is the oldest release (2026-09-10, $0.13/$0.59), not the latest. Check `canonical_slug` and `created` on `https://openrouter.ai/api/v1/models` before changing it. Six `analyze` runs with both kinds of ideas took 22–107s. There is no free default since OpenRouter withdrew `nvidia/nemotron-3-super-120b-a12b:free` (0.20.3).
- Default classify model: the same model, used for problem routing and for patent classification during ingest. It replaced `deepseek-v4-flash`: 12 of 12 patents and 8 of 8 problems classified, with the expected method for all 8 problems (v4-flash: 7 of 8). **It must support structured outputs** — since 0.18.0 every call ships a strict `json_schema`, and a model without that support stalls instead of erroring (see the `openrouter/nvidia/nemotron-3-nano-30b-a3b:free` regression).
- Default embeddings: `openrouter/qwen/qwen3-embedding-8b` ($0.01 per M tokens, requested at 768 dimensions). Replaced `openrouter/nvidia/llama-nemotron-embed-vl-1b-v2:free` after OpenRouter withdrew it and every patent search 404'd. **Vectors from different models are not comparable even at the same dimension**, so `PatentStore` records the model in `embedding_meta` and raises `EmbeddingModelMismatchError` on search or insert when it differs from the config. The check is off when a caller passes its own `dimensions` or `vector_store`, unless `embedding_model` is passed too.
- Alternative classify model: `openrouter/google/gemini-3.1-flash-lite-preview` ($0.25/$1.50 per M tokens — pricier than the default, but a useful second opinion if DeepSeek is degraded). Set either via the `--classify-model` flag or `llm.classify_model` in config. `classify_patent()` sets `max_tokens=8192` to avoid reserving the full 65K output window against credits. `_complete` sends this cap on the wire as `max_completion_tokens` (newer OpenAI models reject `max_tokens`; litellm translates it per provider).
- **Free classify models are a trap.** Most free-tier OpenRouter models do not advertise `structured_outputs`, and the failure is silent: the request hangs until the client timeout rather than returning an error. Check `supported_parameters` on `https://openrouter.ai/api/v1/models` before switching.

## References

- Design spec: `docs/specs/2026-03-14-triz-ai-design.md`
- Config: `~/.triz-ai/config.yaml` (default), overridable via `--config` CLI flag or `TRIZ_AI_CONFIG` env var. Values support `${VAR}` and `${VAR:-default}` env var interpolation; `$$` escapes a literal `$`. Unset/empty `${VAR}` (no default) fails at startup with a field-path error (e.g. `llm.api_key: environment variable LITELLM_MASTER_KEY is not set`).
- API keys: `.env` file (loaded via python-dotenv) or env vars per litellm conventions (`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, etc.)
- SSL: For corporate proxies with internal CA certs, set `llm.ssl_verify: false` in config. This creates a custom OpenAI client with `openai.DefaultHttpxClient(verify=False)` (not `httpx.Client`: openai 3.x uses httpx2 and does not install httpx) passed to litellm via `client=`.
- LLM backend: `litellm` is an optional dependency (`pip install triz-ai[litellm]`). Without it, the `openai` SDK is used as fallback and requires `api_base` in config pointing to an OpenAI-compatible endpoint (e.g. a self-hosted litellm gateway). With litellm installed, any provider works directly.
