# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **The stages of the evolution trends now follow published sequences** where we found one, mostly Mann's:
  - Micro-level: from a solid block through particles, liquid and gas to a field. "Molecular" and "atomic" had no source.
  - Dynamism: hydraulic and pneumatic parts were wrongly in the field stage. Control is now described separately, up to intelligent feedback.
  - Human involvement: from a person alone to no person needed. "Improves itself" had no source.
  - Coordination: the last stage now includes using the pauses of one action for another one.
  - The number of stages has changed, so stage numbers in saved results are not comparable.

## [0.24.1] - 2026-12-24

### Fixed

- **Principle 27 (cheap short-living objects) said the opposite of what it means:** to replace an *inexpensive* object with several inexpensive ones. It now says *expensive*. The matrix recommends this principle in 122 of its 1,248 classic cells.
- The transition to the micro-level (trend 4) now ends with fields, after the atomic level.

### Added

- The `LICENSE` file with the MIT license. The package was already declared as MIT, but the file was missing.

### Changed

- The descriptions of the 40 principles and of parameters 1-39 are now in our own words. Many followed two articles of The TRIZ Journal closely. Numbers and names have not changed.
- The separation between parts and whole now includes combining systems, which Altshuller lists as a way to resolve physical contradictions.

## [0.24.0] - 2026-12-24

**After upgrading:** the options `--deep`, `--deep-model` and `--reasoning-effort` no longer exist, and neither does the module `triz_ai.engine.ariz` with `orchestrate_deep()`. Use `analyze` and `route()` instead. Old config files still load.

### Fixed

- **The standard solutions of the Su-Field method are now the published 76.** Up to 0.23.0 there were only 55, and 32 of them had a number that means something else in TRIZ books, or were no standard solutions at all. The numbers now match Altshuller's list. The descriptions are in our own words.
- A recommended standard solution always gets the name that belongs to its number, because both now come from our list. If the model gives the exact name with a wrong number, the name counts. Unknown ones are left out.
- If the Su-Field method finds no standard solution, the output now says so instead of only leaving out the inventive ideas.

### Removed

- **The deep mode (`--deep`).** It took about 3 minutes and gave less useful ideas than the normal mode in our test: it won 4 of 20 problems and lost 14. A simpler version did better, but did not clearly beat the normal mode either. The [test](https://github.com/flyersworder/triz-ai/tree/main/experiments/deep-test) used the default model. For better ideas, try a stronger model with `--model`.
- The settings `llm.deep_model`, `llm.reasoning_effort`, `llm.deep_request_timeout` and `llm.deep_max_output_tokens`. They are ignored if they are still in a config file.

## [0.23.0] - 2026-12-24

**After upgrading:**

- `analyze` recommends other TRIZ principles than before for most contradictions, because the matrix is now the published one.
- Python code that reads `solution_directions` gets about 6 entries instead of 3. Use `route(..., ideas="inventive")` for TRIZ ideas only.
- `analyze` takes longer, up to about two minutes with the default model. `--ideas practical` takes about 10 seconds.

### Added

- **`analyze` now gives practical and inventive ideas**, in two labelled groups. The inventive ones come from TRIZ. The practical ones come from a plain prompt without TRIZ, which was better at useful answers in our test. Both run at the same time. `--ideas practical` or `--ideas inventive` gives only one kind. If one of them fails, you still get the other.
  - **For Python users:** `route()` has the new option `ideas`, and its default `"both"` makes `solution_directions` longer, usually 6 entries instead of 3. Each entry has a `kind`, and the inventive ones come first. Use `ideas="inventive"` for the old list. Results without a TRIZ analysis have the method `"plain_prompt"`. `practical_error` says why practical ideas are missing.
- **`analyze` now checks its inventive ideas**, for all six methods. A second step keeps the inventive core of each idea, repairs what would not work, and replaces ideas that repeat a practical one. In tests, checked ideas were more useful than unchecked ones for 30 of 30 technical contradictions, and the share of repeated ideas fell from 37% to 1-4%. It takes one more model call. If the check fails, you get the unchecked ideas and a note. `details["ideas_checked"]` has the outcome.
- The tests behind these changes are in `experiments/method-test` and `experiments/quality-test`, with all data and scripts.

### Fixed

- **Most of the contradiction matrix was wrong.** For parameters 1-39 it was meant to be the classic TRIZ matrix, but only 249 of the 1,248 filled cells had the right principles, in all versions up to 0.22.2. 234 cells that are blank in the original were filled. The matrix is now the published one, checked against two independent copies. For blank cells, `analyze` uses general principles and says so.
- Web evidence that was learned for the classic parameters up to 0.22.2 is ignored, because pages were only checked against the wrong principles. It builds up again with use. Saved pages that are still waiting are checked against the right ones. Evidence from patents is not affected.
- `matrix seed` no longer fills blank cells of the classic matrix.
- `analyze` could return a suggestion that was only a title and "...". Suggestions without a real description are now left out. If none is left, the model is asked once more. If that fails too, the analysis has no suggestions and says why.
- `analyze` now shows an error when writing the suggestions fails. Before, the suggestions were missing and only a log message told why. The reason is also in the new field `suggestions_error` of the result.

### Changed

- **`--deep` is now marked as experimental.** With the default model, its ideas were less useful than those of the normal mode (4 to 14 of 20 problems) and not more novel (9 to 9), and it takes about 3 minutes.
- Patents count as relevant up to a distance of 0.96 instead of 1.0 with the default embedding model. Before, battery patents reached 9 of 60 problems from other fields, now 1.
- Text in square brackets, such as `[0/90]`, is no longer lost in the printed ideas.
- The output says when a matrix entry was written by an AI model. This is the case for the modern parameters (40-50), which have no published data.
- `analyze` exits with code 1 if no ideas could be written. The analysis is still shown.
- `matrix stats` shows the classic matrix and the modern parameters separately.

## [0.22.2] - 2026-12-24

### Documentation

- **Correction:** 0.22.1 said that web search made suggestions more useful. A larger test, with 60 problems from two fields and three judges, did not confirm this. It did confirm that `analyze` needs no patent database. The README and `docs/patents-vs-web-search.md` have the new results.
- The scripts and data of the test are in `experiments/evidence-test`. They are not part of the PyPI package.

## [0.22.1] - 2026-12-23

### Fixed

- **Some problems got no solution directions at all.** The contradiction matrix has no principles for 105 combinations that involve a modern parameter (40-50), such as safety. `analyze` now uses the principles that the matrix recommends most for the two parameters, and says which ones. Principles learned for such a combination come first. In a test with 30 battery problems, this affected 10 of 90 runs.
- **A contradiction of a parameter with itself is rejected.** The model is asked once more, and then the error suggests `--method physical_contradiction`.

### Documentation

- The README explains why `analyze` needs no patent database, and shows how to connect a web search. The evidence is in `docs/patents-vs-web-search.md`.

## [0.22.0] - 2026-12-23

**After upgrading:**

- If you ingested patents with 0.20.3 or 0.21.0 and the default models, some are probably unclassified. Ingest `.json` files again to fix this.
- If you use patents with an embedding model other than the default, set `embeddings.max_distance`. Without it, unrelated patents can steer the answers.

### Fixed

- **Solution directions were written without reading the evidence.** The prompt listed only the title of each patent or search result, while asking the model how those patents solved similar problems. It now includes up to 1,000 characters of each abstract.
- **Search results were dropped when patents were present.** The prompt kept the first five items and patents always came first, so five patents hid every web result, although the output still listed them. Sources now take turns, up to six items in total, and each item names its source.
- Text from context-stage tools was included in the patent and web searches, which then looked for that text instead of the problem. Searches now use the problem alone.
- Search-stage tools that return `content` instead of `abstract` no longer lose their text.
- **Token limits were too low for the default models, which reason before they answer.**
  - `ingest` left most patents unclassified: 7 of 10 failed in a test. Ingest `.json` files again to classify the patents that were missed. Ingesting `.txt` or `.pdf` files again adds duplicates.
  - `analyze --deep` failed in its first pass in 5 of 6 tests, and sometimes in its last. `llm.deep_max_output_tokens` now covers both and defaults to 32768 (was 16384). If a model allows less, the limit is lowered automatically.
  - `consolidate` failed to validate any web result.
- **Web results were lost when their validation failed.** They were marked as consolidated anyway. They are now kept for the next run and reported. An outage stops the run, and automatic runs stop starting new checks after two minutes.
- **Web results were overcounted as evidence for the contradiction matrix.** One page could count several times, principles that were never recommended were accepted, and a principle was credited to every accepted page in its group. Web evidence recorded by earlier versions is now ignored, because its counts cannot be corrected. Patent evidence is not affected.

### Added

- `embeddings.max_distance` leaves out patents that are too far from the problem. The nearest five used to be included however unrelated they were, and with abstracts in the prompt, battery patents steered the answer to a GaN converter question in 10 of 10 test runs. The default is 1.0 for `qwen3-embedding-8b` at 768 dimensions. Other embedding models and custom vector stores have no cutoff until you set one.

### Changed

- `llm.default_model` and `llm.classify_model` are now `openrouter/deepseek/deepseek-v4.1-flash-1214`. On OpenRouter the plain `deepseek-v4.1-flash` is the oldest release of that model. The December one is cheaper ($0.02/$0.10 per M tokens against $0.13/$0.59) and classified patents about three times faster. It also replaces the older `deepseek-v4-flash` for classification.
- The solution prompt tells the model to ignore material that does not fit the problem, and to treat it as information rather than instructions.
- Web text saved for self-evolution is limited to 1,000 characters per result.

## [0.21.0] - 2026-12-23

### Fixed

- **Patent search returned nothing on the default config.** OpenRouter withdrew the default embedding model `openrouter/nvidia/llama-nemotron-embed-vl-1b-v2:free`, so every embedding call returned 404 and `analyze` carried on without patent examples. The default is now `openrouter/qwen/qwen3-embedding-8b` ($0.01 per M tokens), still at 768 dimensions.

  **Existing databases need one run of `triz-ai reembed`.** Vectors from different models cannot be compared. Until you run it, `analyze` warns and continues without patent examples. This also applies if you set your own `embeddings.model`, because older databases do not record which model they used.
- Re-ingesting a patent that already had an embedding failed with `UNIQUE constraint failed`, because sqlite-vec ignores `INSERT OR REPLACE`. The old vector is now replaced.
- `evaluate()` reported "Highly novel — no close prior art found" when the patent search itself had failed. It now raises the error.
- `llm.ssl_verify: false` crashed on installs without the litellm extra when openai 3.x was present, because openai 3.x no longer installs `httpx`. Both SDK generations now work.
- A missing Python package was reported as "Model not found".
- Patent PDFs were stored under their page header, such as `US011476481B2`, instead of their title. The title now comes from field (54) on the front page. Other PDFs use the top line of the first page. Patents already ingested keep their old title.

### Added

- `triz-ai reembed` rebuilds patent embeddings with the configured model, including at a different dimension. Classifications, matrix observations, candidates and search observations are kept. Nothing is replaced until every new vector has been computed; `--skip-failed` continues without patents the model rejects.
- The database now records which embedding model made its vectors. Searching or ingesting with a different model raises `EmbeddingModelMismatchError` instead of returning meaningless matches. The check is off for `PatentStore` callers that pass their own `dimensions` or `vector_store`, unless they also pass `embedding_model`.
- Patents stored without an embedding, for example because they were ingested while the old default model was unavailable, are now reported. Search raises `MissingEmbeddingsError` if no patent has one, and warns if some do not.

### Changed

- A failed patent search prints one line with the reason instead of a long traceback, and embedding errors name the model and the `embeddings.model` config key. Ingest warnings now say why a patent could not be embedded.
- Dependencies upgraded (`uv lock --upgrade`), including litellm 1.106.6 → 1.115.0, openai 2.54.0 → 3.76.1 and huggingface-hub 1.33.0 → 2.8.0. Without the litellm extra, openai 3.x trusts the operating system's certificates instead of the `certifi` bundle, so install a corporate CA there or set `SSL_CERT_FILE`.
- PDF ingestion uses `pypdfium2` instead of `pdfplumber`. This removes six packages, including pillow and its unfixed advisory GHSA-rr9w-vmjp-9cg9. Text now comes out in the order it was drawn in the file, not top to bottom, so columns are no longer interleaved but headers and footers can move.
- The filelock override floor is now `>=4.3.0`, below which filelock has known advisories.
- Pre-commit hooks updated: ruff v0.17.0 → v0.17.8 and validate-pyproject 0.26 → 0.27.

## [0.20.3] - 2026-10-29

### Fixed

- **Every `analyze` call failed with "Model not found" on the default config.** OpenRouter withdrew the free tier of the default model `openrouter/nvidia/nemotron-3-super-120b-a12b:free`; requests now return 404 with `This model is unavailable for free`. The default is now `openrouter/deepseek/deepseek-v4.1-flash` ($0.045/$0.50 per M tokens), which supports strict structured outputs. There is no longer a free default model. Configs that set `llm.default_model` explicitly to the old free slug must be updated by hand.

  v4.1-flash is noticeably slower than `deepseek-v4-flash`: a full `analyze` on the same problem took 130s against 33s. Pass `--model openrouter/deepseek/deepseek-v4-flash` (or set `llm.default_model`) if latency matters more than answer quality.
- README `--deep-model` examples pointed at `openrouter/deepseek/deepseek-r1:free`, which OpenRouter no longer serves, and at `anthropic/claude-sonnet-4-6`. They now use `openrouter/deepseek/deepseek-r1-0528` and `openrouter/anthropic/claude-sonnet-5.5`, so every example runs with just an OpenRouter key.

### Changed

- litellm 1.103.7 → 1.106.6 in the lockfile (#64). litellm ≥1.104 caps `filelock<4`, but filelock 3.x carries advisories fixed only in 4.2.1, so `filelock>=4.2.1` is now a `[tool.uv]` override. litellm only uses filelock in its proxy-admin CLI, which triz-ai never calls.

## [0.20.2] - 2026-10-10

### Fixed

- **Newer OpenAI models rejected every call with `Unsupported parameter: 'max_tokens'`** (#53). `_complete` capped output with `max_tokens`, which OpenAI has deprecated in favour of `max_completion_tokens`; reasoning models such as `gpt-6-luna` return a 400 for it. Gateways only rewrite the parameter for models they already recognise, so a new model name received it as sent. Both backends were affected: the `openai` SDK passes kwargs through untouched, and litellm forwards `max_tokens` verbatim for any openai/azure model missing from its registry. The cap now goes on the wire as `max_completion_tokens` in both branches. litellm still translates it per provider (Anthropic `max_tokens`, Gemini `max_output_tokens`), and OpenRouter accepts it natively, so the 1024-token cap on classify calls survives. For reasoning models the budget now includes reasoning tokens.
- The `openai` dependency floor was `>=1.0`, but `_complete` sends `reasoning_effort` (added in openai 1.58) and now `max_completion_tokens` (1.45). An older SDK pinned by another package raised `TypeError: unexpected keyword argument`. The floor is now `>=1.58.0`.
- The output-budget error now also covers the fixed 1024-token classification and validation calls, not only `llm.deep_max_output_tokens`, which does not apply to them.
- A reply with no message content (a refusal or an empty response) now raises a clear `ValueError` naming the model, instead of `TypeError` from `json.loads(None)`. It is still retried once, as before.

### Changed

- Dependencies upgraded (`uv lock --upgrade`), including litellm 1.97.0 → 1.104.2 and pydantic 2.13 → 2.14. litellm now pulls in `boto3`. Its widened return-type stubs needed `cast`s in `LLMClient`.
- Pre-commit hooks updated: ruff v0.15.6 → v0.17.0 (now the `ruff-check` hook id) and validate-pyproject v0.25 → 0.26. The ruff hooks are limited to Python files because ruff 0.17 also formats code blocks in Markdown.

## [0.20.1] - 2026-08-20

### Fixed

- **Deep mode failed on pass 3 with a misleading JSON parse error.** `verify_and_synthesize` hard-coded `max_tokens=6144`, but pass 3 is the largest generation in the system — it judges every candidate from every method in a single response. Measured completion tokens on a simple heat-sink problem: **8492, 10558, 11547**. Every one overruns 6144, so the call came back with `finish_reason: "length"`.

  The overrun then reached `json.loads`, and because the default model emits its chain of thought into the content field, it spent the entire budget reasoning before emitting any JSON at all — so the content began `"We need to verify each candidate..."` and the error was `Expecting value: line 1 column 1 (char 0)`. That points at malformed JSON, which is why this looked like intermittent flakiness from a bad model rather than a fixed budget being too small. It was deterministic all along: it failed whenever the candidate set was large enough to need more than 6144 tokens.

  Three changes: the budget is now `llm.deep_max_output_tokens` (default 16384); `_complete` checks `finish_reason` and raises `TruncatedResponseError` naming the budget and the config key to raise; and that error is non-retryable, since retrying under the same budget overruns it again at 70–200s per attempt.

  Verified with a live deep run: completes in 181s with `finish_reason: stop` at 11547 completion tokens.

## [0.20.0] - 2026-08-20

### Added

- **Bounded LLM and embedding calls.** New `llm.request_timeout` (default 120s), `llm.max_retries` (default 1), and `embeddings.request_timeout` (default 30s). Previously no timeout was passed at all, so calls inherited litellm's own default of **6000 seconds** — 100 minutes. That is why a dead provider hung the CLI instead of failing, and why the 0.19.0 classify-model outage took five minutes to surface rather than seconds.

  Two behaviours were measured against a black-hole server (a socket that accepts connections and never replies) rather than assumed, because both determine the defaults:

  - **The timeout is per attempt, not per call.** Worst case for one completion is `request_timeout * (max_retries + 1)` plus backoff — 240s at the defaults. `litellm.completion` honours this exactly: 5s/0 retries measured 5.02s, 5s/2 retries measured 16.28s.
  - **`litellm.embedding` retries ~3 times internally and cannot be stopped.** `num_retries=0`, `max_retries=0`, and passing a pre-built `openai.OpenAI(max_retries=0)` client all produced the same ~3.25x multiple of the timeout. So the embedding bound is separate from and far below the completion one: sharing a single 120s value would have meant a ~390s embedding hang, worse than the bug being fixed.

  A third bound, `llm.deep_request_timeout` (default 600s), covers ARIZ deep-mode passes 1 and 3. Pass 3 verifies every candidate from every method in one call and was measured at 52s / 70s / 102s / 115s / 122s / 159s / 283s across runs on both the free default model and `deepseek-v4-flash` — so the ordinary 120s bound would cut off legitimate work. One run under the 120s bound spent 283s on a single verification, burning two full timeouts before the application-level retry succeeded; the separate bound avoids paying that.

  The application-level retry in `_complete` forwards the caller's `timeout` through its recursion. It previously did not, so a deep-mode rescue attempt silently dropped from `deep_request_timeout` back to the ordinary `request_timeout` — defeating the longer bound in precisely the case it exists for, since that retry is what rescues a slow pass 3.

  When `ssl_verify: false`, litellm is handed a client built with `max_retries=0`. litellm applies its own `num_retries` on top of the client's, so a retrying client multiplied the bound — `(num_retries + 1) * (max_retries + 1)` attempts, up to ~480s against the 240s documented — rather than adding to it.

  Also adds `tenacity` to the `litellm` extra. litellm imports it lazily to honour an explicit `num_retries`, but does not declare it, so any retryable failure died with *"tenacity import failed"* — masking the real error. This surfaced immediately once `num_retries` started being passed: a deep run reported the tenacity error where the actual cause was the free model rejecting `reasoning_effort`.

  Both are pinned by `tests/test_request_timeout.py`, which drives the real client against the black-hole server. `test_embedding_retries_are_not_controllable` fails if a future litellm makes the internal retries controllable, at which point the embedding default can be raised.

  Documented in README (`### Timeouts`) and CLAUDE.md (`## Timeouts and Retries`). A live `analyze` completes in ~29s, well inside the new bounds.

## [0.19.0] - 2026-08-20

### Changed

- **Default cost change — `llm.classify_model` is no longer free.** It is now `openrouter/deepseek/deepseek-v4-flash` ($0.089/$0.177 per M tokens, 1M context), where it was previously `openrouter/nvidia/nemotron-3-nano-30b-a3b:free`. This is a fix for a hard failure (see below), not a preference change, but it does mean a fresh install now needs an OpenRouter account with credit rather than a free-tier account. Classification prompts are small, so the practical spend is minimal.

  To restore a free model, set `llm.classify_model` in `~/.triz-ai/config.yaml`. Two things must hold, and both fail silently as a hang rather than an error: the model must actually be **serving** (still being listed on OpenRouter is not the same thing), and it must advertise **`structured_outputs`** in `supported_parameters` at <https://openrouter.ai/api/v1/models> — as of this release only 8 of OpenRouter's 20 free models qualify on the second count. `llm.default_model` is unchanged and still free.

### Fixed

- **`analyze` hung indefinitely on the default classify model.** `llm.classify_model` defaulted to `openrouter/nvidia/nemotron-3-nano-30b-a3b:free`, which stopped serving. It is *still listed* on OpenRouter — so the model catalogue gives no warning — but every request to it now hangs until the client timeout instead of erroring. Measured across three request shapes: plain (300.3s), `json_object` (302.7s), and strict `json_schema` (300.2s) all timed out, so this is the endpoint being dead rather than anything schema-specific. Independently, that model also does not advertise `structured_outputs` in its `supported_parameters`, which means it was never a valid choice for this codebase after 0.18.0 started shipping `response_format={"type": "json_schema", "strict": True}` on every call — two separate defects, either one sufficient to break it. Because problem routing runs on `classify_model`, this took out `analyze` entirely: the command sat for the full timeout and then reported *"Request timed out. The LLM provider may be slow or unreachable."*, which points at the network rather than the real cause. The default is now `openrouter/deepseek/deepseek-v4-flash` ($0.089/$0.177 per M tokens, 1M context, structured outputs supported) — the same model family already used to verify the 0.18.1 strict-mode fix end-to-end. Verified with a live `analyze` run that completes routing, patent search, and solution generation.

### Dependencies

- Upgraded all 38 packages to latest, every one staying in-major: `openai` 2.38.0 → 2.54.0, `litellm` 1.86.2 → 1.97.0, `pydantic-settings` 2.14.2 → 2.15.0, `typer` 0.26.2 → 0.27.1, `pytest` 9.0.3 → 9.1.1, `ruff` 0.15.15 → 0.16.3, `pdfminer-six` 20251230 → 20260107, plus 31 transitive. `uvx uv-secure uv.lock` reports clean.

  Because the unit tests mock both `litellm` and `openai`, a green suite cannot detect an SDK breaking change. The upgrade was verified separately by introspecting every openai kwarg and response path the code touches, then driving both backends against a local mock API server (19 assertions on the actual wire traffic, covering the litellm path, the openai fallback, and the `ssl_verify=False` httpx path).

  `httpx` stays at 0.28.1 deliberately: httpx 2.x ships under a separate distribution name (`httpx2`), `openai` takes it only via the opt-in `openai[httpx2]` extra, and `litellm` still requires `httpx>=0.28.0,<1` — so the httpx2 path is unavailable while litellm is the default backend.

## [0.18.1] - 2026-05-28

### Fixed

- **Strict structured-output 400 on free-form schema fields** (issue [#21](https://github.com/flyersworder/triz-ai/issues/21)). The 0.18.0 strict-schema switch (`response_format={"type": "json_schema", "strict": True}`) exposed a latent footgun: six response models passed bare `dict` / `list[dict]` fields to `_complete`, which pydantic serializes to a property-less object (`{"type": "object"}`). `_strictify_schema` correctly stamps `additionalProperties: false` on every object, but cannot synthesize `properties` for an untyped dict — so the field stayed `{"type": "object", "additionalProperties": false}`, which OpenAI/Azure strict mode rejects with *"'required' is required to be supplied and to be an array including every key in properties."* This 400'd **5 of the 6 routable methods** — `physical_contradiction`, `su_field`, `function_analysis`, `trimming`, and `trends` — plus `classify_patent` (patent ingestion). Only `technical_contradiction` (the default/fallback, whose models already had concrete schemas) was safe, which is why contradiction-shaped problems worked while everything else crashed; non-TRIZ exploratory queries (e.g. *"find applications for automotive-grade dual 3D magnetic sensor"*, which the router classifies as trends) reliably hit the dead path. Observed in production on gpt-5.2 via Azure/litellm.

  Every bare `dict` / `list[dict]` is now a concrete pydantic submodel so the strict schema carries real `properties` + `required`: `ContradictionPair` (`PatentClassification`), `SeparationPrinciple` (`PhysicalContradictionResult`), `StandardSolution` (`SuFieldResult`), `FunctionComponent` / `FunctionRelation` / `ProblemFunction` (`FunctionAnalysisResult`), `TrimmingComponent` / `TrimmingCandidate` / `RedistributedFunction` (`TrimmingResult`), and `TrendStage` / `NextStage` (`TrendsResult`). `RedistributedFunction` aliases its `from_` field to the JSON key `"from"` (a Python keyword) so the wire schema still matches the prompt. Engine consumers switched from dict-subscript to attribute access and now `.model_dump()` into `AnalysisResult.details` (with `by_alias=True` for the redistribution case), keeping the CLI renderers and JSON output unchanged. Verified end-to-end: all 6 methods now complete a live strict-mode call (DeepSeek V4 via OpenRouter), including the issue's original failing trends query.

### Added

- **Regression canary `test_no_property_less_objects_in_response_models`.** Mirrors the existing `test_no_oneof_or_allof_in_response_models` guard: strictifies every response model passed to `_complete` and asserts none emits a property-less object — the exact shape strict structured-output rejects. The shared model list was extracted into a `_response_models_for_complete()` helper so both canaries have a single source of truth. A future bare-`dict` field now fails CI instead of reaching a strict provider.

### Dependencies

- **`uv lock --upgrade` refresh** (24 packages). Notable: **litellm 1.83.14 → 1.86.2** (the LLM gateway carrying the strict-schema translation); **openai 2.24.0 → 2.38.0** — freed to float forward now that litellm 1.86 relaxed the `<2.27` transitive cap that had held it at 2.24.0 since 0.17.0; **pydantic 2.12.5 → 2.13.4 / pydantic-core 2.41.5 → 2.46.4** — the validation layer this release's alias + strict-schema fix depends on, re-verified green (306 tests + live 6-method smoke); **typer 0.23.1 → 0.26.2**, **click 8.1.8 → 8.4.1**, **ruff 0.15.12 → 0.15.15**, **tiktoken 0.12.0 → 0.13.0**, **tokenizers 0.22.2 → 0.23.1**, **huggingface-hub 1.14.0 → 1.16.1**.

## [0.18.0] - 2026-05-16

### Fixed

- **Deep-mode JSON malformation on free models** (issue [#18](https://github.com/flyersworder/triz-ai/issues/18)). `LLMClient._complete` previously requested structured output via `response_format={"type": "json_object"}` — OpenAI's *loose* JSON mode, which only hints to the model that valid JSON is expected and leaves shape enforcement to post-hoc pydantic validation. On the default free `nvidia/nemotron-3-super-120b-a12b:free` model with deep ARIZ-85C schemas (`StructuredProblemModel`, `SolutionVerification`), this reproducibly produced malformed output containing literal junk keys (`"," : ":"`, leading colons on enum-like fields) — verified empirically against the SiC MOSFET EMI canonical problem on 2026-05-16. The single retry-with-stricter-prompt fallback was not enough to recover, so deep mode was effectively broken on the free model and the workaround was "switch to a paid model."

  `_complete` now requests `response_format={"type": "json_schema", "json_schema": {..., "strict": True}}` — OpenAI's Structured Outputs (GA Aug 2024), which enforces the schema *server-side* across all providers. LiteLLM translates the contract to provider-native mechanisms (Anthropic tool-use for Claude, schema-typed function calling for Gemini, OpenRouter pass-through for everything else), so the provider-portability story is unchanged. End-to-end smoke-tested against `nemotron-3-super-120b-a12b:free` + deep mode + the canonical broken problem: now produces a complete `StructuredProblemModel` + clustered synthesis where it previously failed.

  Why not migrate to the Responses API (as issue #18 originally proposed)? Path probing in `scripts/probe_responses_api.py` showed that the bug is in the *output-shape contract* (loose `json_object` vs. strict `json_schema`), which is orthogonal to API surface. Both contracts are available on `chat.completions` too — and staying on `litellm.completion()` avoids the less-mature LiteLLM `responses()` shim, keeps LiteLLM as the single provider-portability layer (no second abstraction), and means no `api_style` config knob, no dual-mode plumbing, no future maintenance of two code paths. Single-argument change; minimum-blast-radius fix.

### Added

- **`_strictify_schema(dict) -> dict` helper in `llm/client.py`.** OpenAI strict-mode schemas have three non-default-pydantic requirements: every object needs `additionalProperties: false`; every property must appear in `required` (optional fields express nullability via `anyOf` with `"type": "null"`, not by omission); and `default` keys are forbidden anywhere. The helper walks the pydantic-emitted JSON Schema tree, applies all three rewrites, and recurses into `$defs` so referenced types are strictified too. Returns a fresh deep copy — callers may reuse the input dict.

## [0.17.0] - 2026-05-16

### Added

- **Concordance metadata for deep ARIZ-85C synthesis** (issue [#19](https://github.com/flyersworder/triz-ai/issues/19)). When multiple TRIZ tools in a deep-mode run converge on the same inventive idea — a frequent pattern for sharply-defined contradictions where the strongest principle is unambiguous — Pass 3 now clusters the cross-method solution directions and annotates each `SynthesizedSolution` with `supported_by_methods` and `source_direction_titles`. The CLI surfaces this as a `[N methods agree: ...]` badge next to each solution title and a `Merged from: ...` traceability line. Multi-method convergence is a positive ARIZ signal (multi-tool validation), not duplication noise — this change reframes it accordingly rather than hiding it. Single-method directions are still preserved with no badge.

  Under the hood: `solution_verification_prompt` now instructs the LLM to cluster directions by underlying mechanism (using `principles_applied` as a strong cross-method hint) and emit one synthesized solution per cluster — never one per input direction. Pass 3 receives full per-direction context (title + description + principles) instead of the prior title-only summary; `max_tokens` for `verify_and_synthesize` raised 4096 → 6144 to accommodate the expanded output schema.

### Changed

- **Deep-mode CLI rendering reordered.** Synthesized solutions now appear *above* per-tool dumps, which are demoted to a "Method Details" section below. The per-tool transparency is retained — deep-mode users paying for redundant multi-tool coverage still see every pipeline's findings — but the primary clustered answer is what they see first.
- **Defense in depth against LLM provenance hallucination.** `verify_and_synthesize` clamps LLM-returned `source_direction_titles` and `supported_by_methods` against the actual input candidate set. Even when the prompt instructs "exact, character-for-character matches," LLMs paraphrase under heavier prompts; the post-call clamp guarantees the `Merged from:` and `[N methods agree]` rendering reflect only real inputs. Mirrors the `validated_obs_ids` pattern from PR [#8](https://github.com/flyersworder/triz-ai/pull/8).

### Dependencies

- **`uv lock --upgrade` refresh** (22 packages). Notable: **litellm 1.83.10 → 1.83.14** (patch updates on the LLM gateway; both ends carry the SQL/template injection fixes from 1.83.7+), **rich 14.3.4 → 15.0.0** (major bump on the CLI rendering library — full deep-mode rendering re-validated, all 291 tests green), **cryptography → 48.0.0** (transitive), **pydantic-settings 2.13 → 2.14**, **ruff 0.15.10 → 0.15.12**, **pre-commit 4.5 → 4.6**. `openai` held at 2.24.0 by litellm's transitive cap (latest litellm caps openai <2.27); deliberately preferred the patched-litellm path over a newer-openai one.

## [0.16.3] - 2026-05-12

### Security

- **urllib3 2.6.3 → 2.7.0**: patches two high-severity advisories. **GHSA-mf9v-mfxr-j63j** — decompression-bomb safeguards bypassed in the streaming API: when `HTTPResponse.drain_conn()` ran after a partial read, and during the second `HTTPResponse.read(amt=N)`/`stream(amt=N)` call against a Brotli-decoded response. **GHSA-qccp-gfcp-xxvc** — pools created via `ProxyManager.connection_from_url` did not strip headers in `Retry.remove_headers_on_redirect` when redirecting to a different host, so sensitive headers (e.g. `Authorization`) leaked across origins through proxied low-level redirects. Resolves Dependabot alerts #21 and #22. PR [#16](https://github.com/flyersworder/triz-ai/pull/16)

### Fixed

- **`PatentStore` now honors `EmbeddingsConfig.dimensions`**: previously `PatentStore.init_db()` always created `SqliteVecStore` at the library default `dimensions=768`, regardless of the configured embedding model. Any non-768-d model (e.g. `text-embedding-3-small` → 1536) produced `sqlite3.OperationalError: Dimension mismatch` on every search, which `engine/analyzer.py` swallowed as "Patent search failed, continuing without examples" — so analyses ran indefinitely with zero patent retrieval and no operator-visible signal. `PatentStore.__init__` now accepts `dimensions=` (defaults to `EmbeddingsConfig.dimensions` when no `vector_store` is injected) and forwards it to the auto-created `SqliteVecStore`. `init_db()` additionally inspects `sqlite_master` for an existing `patent_embeddings` schema and raises `ValueError` on dim mismatch with the configured value, pointing users at `init_db(force=True)` to rebuild. Closes [#17](https://github.com/flyersworder/triz-ai/issues/17)

  **Action required for existing deployments**: if your `patents.db` was built at a different embedding dim than your current `EmbeddingsConfig.dimensions` (a strong possibility if you ever overrode the default model — until now, the table was always written at 768-d regardless), the next `analyze`/`init` invocation will now raise `ValueError` instead of silently returning zero patent results. Run `triz-ai init --force` to rebuild the database at the configured dim, then re-ingest patents.

### Changed

- **Version**: Bumped to 0.16.3

## [0.16.2] - 2026-04-24

### Security

- **litellm 1.83.0 → 1.83.13**: patches critical SQL injection in proxy API-key verification and high-severity server-side template injection in `/prompts/test` (both fixed upstream in 1.83.7). Resolves two open Dependabot alerts
- **Override litellm's vulnerable transitive pins**: litellm 1.83.x hard-pins `python-dotenv==1.0.1` (GHSA-mf9w-mj56-hr94, symlink-following in `set_key()`) and `aiohttp==3.13.3` (10 open CVEs). Added `[tool.uv] override-dependencies` to force `python-dotenv>=1.2.2` and `aiohttp>=3.13.4` so the resolver ignores litellm's exact-version pins for these two transitive deps
- **Tightened direct dep floors**: `python-dotenv>=1.2.2` and `litellm>=1.83.7` in `pyproject.toml` so future relocks start from the patched floor

### Changed

- **Version**: Bumped to 0.16.2

## [0.16.1] - 2026-04-21

### Fixed

- **Thread-safety of `PatentStore` and `SqliteVecStore`**: `sqlite3.Connection` was cached on a single instance attribute, which Python's `sqlite3` driver forbids from use across threads. In Flask/Gunicorn workers, `ThreadPoolExecutor` callers, or the ARIZ deep-mode Pass 2 executor, any cross-thread call raised `sqlite3.ProgrammingError`. Both classes now use `threading.local()` so each thread gets its own connection over the same db file. `SqliteVecStore` loads the `sqlite_vec` extension per-connection. Closes [#12](https://github.com/flyersworder/triz-ai/issues/12)
- **Silent observability gap in engine handlers**: `except Exception` blocks across `engine/analyzer.py`, `engine/router.py`, `engine/physical.py`, `engine/trends.py`, `engine/su_field.py`, `engine/function_analysis.py`, `engine/trimming.py`, `engine/ariz.py`, and `engine/evaluator.py` logged a generic `logger.warning(...)` without `exc_info=True`, discarding the exception type and traceback. This is the pattern that let issue #12 persist silently in production — operators saw "Patent search failed" with no trace of the underlying `sqlite3.ProgrammingError`. All fallible-pipeline handlers now preserve tracebacks
- **`init_db(force=True)` on a live store**: closed the `PatentStore` connection before `unlink()` but left the `SqliteVecStore` holding a dangling fd to the deleted inode, causing `sqlite3.OperationalError: disk I/O error` on the next read. The vector store is now also closed before `unlink()`

### Changed

- **`SqliteVecStore` no longer shares a connection with `PatentStore`**: the default wiring now creates a `SqliteVecStore` with its own `db_path` rather than passing `connection=` — each class manages independent thread-local connections to the same SQLite file. The `connection=` parameter still works for callers who explicitly wire a shared connection (caller is responsible for thread-safety in that mode)
- **`insert_patent` commits before writing the embedding**: the patent row must release SQLite's single-writer lock before the vector store's separate connection can acquire it. Consequence: on vector-insert failure the patent row is already persisted; `INSERT OR REPLACE` makes retries idempotent. Atomicity was already best-effort (the `embedding=None` path never held both writes in one transaction)
- **`PRAGMA busy_timeout=5000` on both connections**: Python ≤3.13 defaults to 0 (immediate `database is locked`), so concurrent writers across the two connections need an explicit timeout to wait out contention. Python 3.14 happens to default to 5000 — this change removes the runtime-version dependency
- **Version**: Bumped to 0.16.1

## [0.16.0] - 2026-04-16

### Added

- **Environment variable interpolation in YAML config**: Values in `~/.triz-ai/config.yaml` now support shell-style `${VAR}` and `${VAR:-default}` substitution, resolved once when the config file is first read (before pydantic validation). Unblocks Kubernetes/OpenShift/Docker Compose deployments where API keys arrive via Secrets as environment variables and must not be hardcoded into the YAML or baked into images. Closes [#9](https://github.com/flyersworder/triz-ai/issues/9)
- **Fail-fast on missing secrets**: An unset or empty `${VAR}` (no default) raises `ConfigError` at startup with a field-path error message (e.g. `llm.api_key: environment variable LITELLM_MASTER_KEY is not set (or is empty). Either set it to a non-empty value, or provide a default: ${LITELLM_MASTER_KEY:-}`). This prevents missing-secret bugs from silently sending empty auth headers
- **Shell `:-` default semantics**: Both unset and empty env vars fall back to `default`, matching Docker Compose and Helm conventions. `${VAR:-}` is the explicit opt-in for empty values
- **`$$` escape**: Literal `$` in config values via `$$`; e.g., `$${FOO}` renders as the literal string `${FOO}`
- **Field-path error messages**: Errors name the exact location of the malformed or missing value using dotted + bracketed notation (e.g., `database.vector_options[0].endpoint`), making debugging K8s/OpenShift deployments straightforward
- **`ConfigError` exception**: New exception type for config-loading and interpolation failures, raised before any `LLMClient` instantiation

### Changed

- **`load_config()` preprocesses env vars**: Interpolation runs once between `yaml.safe_load()` and `Settings(**data)`. Pydantic models, `LLMClient`, CLI, and existing tests are unchanged. Backward compatible: YAML files without `${...}` tokens load identically to previous versions
- **Version**: Bumped to 0.16.0

## [0.15.0] - 2026-04-14

### Added

- **Usage-driven self-evolution**: The system learns from web search results encountered during `analyze` calls. When research tools provide results, they are captured as search observations and periodically consolidated into matrix observations and candidate principles — no patent database required
- **`triz-ai consolidate` CLI command**: On-demand consolidation of accumulated search observations. Validates principle assignments via LLM, records matrix observations (with configurable `source_confidence_weight` discount, default 0.6), and proposes candidate principles from low-confidence clusters
- **Auto-consolidation**: Consolidation triggers automatically every `consolidation_interval` analyses (default 25), with no user action needed
- **`SearchObservation` model**: Captures web search results with full analysis context (contradiction pair, recommended principles, confidence, method)
- **`ConsolidationResult` model**: Summary of consolidation runs (observations processed, matrix observations added, candidates proposed, observations pruned)
- **`validate_observations()` LLM method**: New LLM method validates whether web search results genuinely support TRIZ principles recommended during analysis
- **9 new `PatentRepository` protocol methods**: `insert_search_observation`, `get_unconsolidated_observations`, `mark_observations_consolidated`, `prune_observations`, `increment_analysis_count`, `get_analyses_since_consolidation`, `reset_analysis_count`, `get_next_candidate_id`, `get_next_candidate_parameter_id`
- **2 new SQLite tables**: `search_observations` (web results with analysis context), `self_evolution_meta` (consolidation tracking)
- **3 new config fields**: `evolution.consolidation_interval` (default 25), `evolution.retention_days` (default 180), `evolution.source_confidence_weight` (default 0.6)

### Fixed

- **Candidate principle/parameter ID collision**: ID generation now uses `MAX(id)` instead of `COUNT(*)` to avoid collisions when candidates are deleted or status-changed. Fixed in both `evolution/pipeline.py` and `evolution/self_evolve.py`

### Changed

- **Version**: Bumped to 0.15.0

## [0.14.0] - 2026-03-25

### Changed

- **`litellm` is now an optional dependency**: Install `pip install triz-ai[litellm]` for direct access to any LLM provider (OpenRouter, Anthropic, Google, Ollama, etc.). The bare `pip install triz-ai` uses the lightweight `openai` SDK and requires `api_base` pointing to an OpenAI-compatible endpoint (e.g. a self-hosted litellm gateway)
- **`openai` SDK added as core dependency**: Replaces litellm as the default LLM transport for users with an OpenAI-compatible gateway. Lightweight (~2MB vs litellm's ~50MB+)
- **Dual LLM backend in `client.py`**: `HAS_LITELLM` flag selects between litellm (any provider) and openai SDK (OpenAI-compatible endpoints). All `LLMClient` public methods unchanged — no API changes for consumers
- **Cached OpenAI clients**: OpenAI SDK clients are created once and reused across calls (also applies to litellm's SSL-disabled path)
- **Separate `api_base` validation for embeddings**: `_require_api_base(for_embeddings=True)` checks `embeddings.api_base` independently from `llm.api_base`, with a specific error message pointing to the correct config key
- **Version**: Bumped to 0.14.0

## [0.13.0] - 2026-03-23

### Added

- **`--config` CLI flag**: Global option to specify a custom config YAML path — `triz-ai --config /path/to/config.yaml analyze "..."`
- **`TRIZ_AI_CONFIG` env var**: Environment variable override for config path, useful for Docker, CI/CD, and multi-project setups
- **Config path precedence**: `--config` flag → `TRIZ_AI_CONFIG` env var → `~/.triz-ai/config.yaml` (default)
- **`ssl_verify` config option**: `llm.ssl_verify: false` disables TLS certificate verification for corporate proxies with internal CA certs. Creates a custom `openai.OpenAI` client with `httpx.Client(verify=False)` passed to litellm via `client=`
- **`load_config(config_path=)` parameter**: Programmatic API now accepts an explicit config path, complementing the env var and CLI flag
- **`set_config_path()` function**: Module-level setter for config path override, used internally by the CLI callback

### Changed

- **Version**: Bumped to 0.13.0

## [0.12.1] - 2026-03-19

### Improved

- **Prompt engineering overhaul**: Optimized 7 of 18 system prompts for better output quality across different LLMs
  - **Few-shot examples** added to `extract_contradiction`, `classify_patent`, and `classify_problem` prompts — grounds model output with concrete correct examples
  - **Structured "Analysis steps"** added to 5 prompts — lightweight chain-of-thought guidance before JSON output
  - **Confidence calibration** defined in 3 prompts — confidence ranges now aligned with downstream thresholds (e.g., 0.4 RCA trigger in router)
  - **Negative examples / common mistakes** added to 4 prompts — prevents TC/PC confusion, same-parameter-for-both errors, domain-vs-principle conflation
  - **Su-Field field type taxonomy** — 8 TRIZ field types (Mechanical, Thermal, Chemical, Electromagnetic, Optical, Gravitational, Nuclear, Biological) with sub-examples constrain LLM output to proper TRIZ terminology
  - **`classify_patent` prompt fixed** — was missing the engineering parameter list; LLM had to guess parameter IDs without reference
  - **Parameter descriptions** now included in `_parameters_list()` for better disambiguation across all parameter-referencing prompts (7 prompts)

### Changed

- **`_parameters_list()` output format**: Changed from `"ID. Name"` to `"ID. Name — Description"` for improved parameter disambiguation at modest token cost
- **Version**: Bumped to 0.12.1

## [0.12.0] - 2026-03-18

### Added

- **`PatentRepository` protocol**: New 18-method protocol (`patents/repository.py`) defines the full patent storage interface — patents, classifications, candidate principles/parameters, and matrix observations. Any class implementing this protocol can replace the default SQLite backend.
- **Pluggable database backend**: All engine, evolution, and ingestion consumers now type-hint `PatentRepository` instead of `PatentStore`. Alternative backends (Postgres, DynamoDB, etc.) can be plugged via `route(store=my_repo)` or `orchestrate_deep(store=my_repo)`.
- **`database.backend` config field**: `DatabaseConfig` gains `backend: str = "sqlite"` to record the chosen backend; no factory function yet — programmatic usage is the primary plug-in path.
- **Protocol conformance tests**: `test_repository.py` with 6 tests — `isinstance` check, method existence, mock delegation, negative conformance, and static type-checker assertion.

### Changed

- **Type hints across 15 files**: `PatentStore` type annotations replaced with `PatentRepository` in `router.py`, `analyzer.py`, `classifier.py`, `generator.py`, `evaluator.py`, `physical.py`, `su_field.py`, `function_analysis.py`, `trimming.py`, `trends.py`, `ingest.py`, `pipeline.py`, `review.py`, `contradictions.py`, and `ariz.py`
- **`contradictions.py`**: `store: object | None` upgraded to `store: PatentRepository | None`; removed stale `type: ignore[attr-defined]` suppression
- **`ariz.py`**: Added type annotations to `orchestrate_deep()` and `_run_tools()` (`store: PatentRepository | None`, `llm_client: LLMClient`)
- **`PatentRepository` exported** from `triz_ai.patents` package
- **Version**: Bumped to 0.12.0

### Note

- **Zero breaking changes**: `PatentStore` still works everywhere — it satisfies `PatentRepository` structurally. `cli.py` still creates `PatentStore()` concretely. Existing code constructing `PatentStore()` is unaffected.

## [0.11.1] - 2026-03-15

### Fixed

- **Context tools now run before IFR** in `route()` — previously IFR was formulated from un-enriched problem text while context tools ran after; now consistent with `orchestrate_deep()` where context tools already ran first
- **`VALID_STAGES` validation enforced** — `ResearchTool.__post_init__` now validates that all `stages` values are in `{"context", "search", "enrichment"}`; invalid stages raise `ValueError` immediately instead of silently never running
- **Stale docstrings updated** — `route()`, `orchestrate_deep()`, `search_patents()`, `AnalysisResult`, `run_stage_tools()`, and all 6 pipeline functions now document context/enrichment steps

## [0.11.0] - 2026-03-15

### Added

- **Stage-aware research tools**: `ResearchTool` gains a `stages` field (default `["search"]`) so tools can declare participation in `"context"` (before LLM extraction), `"search"` (during patent search), and/or `"enrichment"` (after solution generation)
- **Context stage**: Tools registered for `"context"` run once in `route()` / `orchestrate_deep()` before dispatch; their output is prepended to `problem_text` for all downstream LLM calls
- **Enrichment stage**: Tools registered for `"enrichment"` run after solution directions are generated in each pipeline; results stored in new `AnalysisResult.enrichment` field
- **`run_stage_tools()` helper**: Filters tools by stage, passes a context dict, and handles failures gracefully; exported from top-level `triz_ai` package
- **`run_enrichment_tools()` helper**: Convenience wrapper in `analyzer.py` that calls `run_stage_tools` with `"enrichment"` stage and solution directions as context

### Changed

- **Breaking: `ResearchTool.fn` signature** changed from `(str) -> list[dict]` to `(str, dict) -> list[dict]` — the second argument is a context dict containing at minimum `{"stage": str}` plus stage-specific data (e.g., `principle_ids` for search, `solution_directions` for enrichment)
- **Deep mode tool descriptions** now include `stages` field so the LLM knows what each tool can do at each stage
- **`search_patents()`** now filters research tools by `"search"` stage and passes a context dict with `principle_ids`, `improving_param`, `worsening_param`
- **Version**: Bumped to 0.11.0

## [0.10.0] - 2026-03-15

### Added

- **Pluggable research tools interface**: New `ResearchTool` dataclass lets developers pass additional research tools (web search, BigQuery, Arxiv, etc.) to supplement the built-in patent DB search
- Research tools thread through `route()` and `orchestrate_deep()` into all 6 pipelines via `search_patents()`
- In normal mode, all research tools run automatically; in deep mode, the LLM selects which tools to use based on their descriptions
- Results are deduplicated by title and tagged with a `source` field; tool failures are logged and skipped
- `ResearchTool` exported from top-level `triz_ai` package for easy access

### Changed

- **Version**: Bumped to 0.10.0

## [0.9.0] - 2026-03-15

### Added

- **Deep ARIZ-85C analysis (`--deep`)**: Full 3-pass orchestrator that reformulates problems deeply, runs 2-4 TRIZ tools in parallel, and verifies solutions against the Ideal Final Result
- **Pass 1 — Deep reformulation**: Single rich LLM call identifies both technical contradictions (intensified), physical contradiction (macro + micro), IFR, resource inventory, and recommends tools
- **Pass 2 — Multi-tool research**: 2-4 existing pipelines run in parallel via ThreadPoolExecutor; each receives the reformulated problem and IFR from Pass 1
- **Pass 3 — Verify + synthesize**: Checks each candidate against IFR, scores ideality, synthesizes best elements, identifies supersystem changes
- **Escape hatch**: If no candidate satisfies IFR, automatically swaps TC1/TC2 and re-runs Passes 2-3 (maximum 1 retry)
- **ARIZ Pydantic models**: `StructuredProblemModel`, `SolutionVerification`, `DeepAnalysisResult`, and supporting models for type-safe deep analysis

### Changed

- **`analyze` command**: New `--deep` flag for full ARIZ-85C analysis; mutually exclusive with `--method`. `--deep-model` and `--reasoning-effort` allow using a reasoning model for Passes 1 & 3 while keeping a cheaper model for Pass 2 pipelines
- **Version**: Bumped to 0.9.0

## [0.8.0] - 2026-03-15

### Added

- **Multi-tool TRIZ analysis**: Auto-classifies problems and routes to the best TRIZ tool — technical contradictions, physical contradictions, Su-Field analysis, function analysis, trimming, or evolution trends
- **Problem router**: Classifier + IFR formulation + root cause analysis fallback; `--method` flag to force a specific tool, `--router-model` to use a different model for classification
- **Physical contradiction pipeline**: Identifies opposing requirements on a single property and recommends separation principles (time, space, scale, condition)
- **Su-Field analysis pipeline**: Models substance-field interactions, classifies problem type (incomplete/harmful/inefficient), recommends from 55 standard solutions
- **Function analysis pipeline**: Decomposes system into components and functions, identifies harmful/insufficient/excessive functions with recommendations
- **Trimming pipeline**: Identifies components that can be removed and shows how their functions are redistributed to remaining components
- **Trends pipeline**: Positions technology on 8 TRIZ evolution trends with system operator (9-screen) framing, predicts next evolutionary stages
- **Ideal Final Result (IFR)**: Every analysis now starts with IFR formulation — the ideal breakthrough target
- **Root cause analysis**: Automatically triggered when classifier confidence is low (< 0.4) to reformulate vague problems before routing
- **TRIZ knowledge data**: 4 separation principles, 55 standard solutions (5 classes), 8 evolution trends with stages
- **Knowledge loaders**: `separation.py`, `solutions.py`, `trends.py` following the same `@lru_cache` pattern as existing loaders

### Changed

- **`AnalysisResult` model**: Now tool-agnostic with `method`, `method_confidence`, `secondary_method`, `ideal_final_result`, and `details` dict; contradiction-specific fields kept for backward compatibility
- **`analyze` command**: Routes through the problem classifier by default; add `--method` to force a specific tool and `--router-model` to override the classification model
- **CLI output**: Common header (problem, method, IFR) + method-specific renderer + common patent table + solution directions; tip line suggests secondary method
- **Config**: Added `llm.router_model` (defaults to `classify_model`)
- **Version**: Bumped to 0.8.0

## [0.7.0] - 2026-03-15

### Added

- **Patent assignee field**: `assignee` column in patents table and Patent model — engineers see which companies solved similar problems
- **Hybrid patent search**: `search_patents_hybrid()` combines vector similarity with TRIZ principle overlap and contradiction matching for more relevant patent results
- **Solution directions**: `analyze` now generates 2-3 concrete, actionable solution directions that apply recommended TRIZ principles to the user's specific problem
- **Enriched patent examples**: `analyze` output now includes assignee, filing date, and matched TRIZ principles for each patent
- **Source patent in ideas**: `discover` ideas now reference the patent that inspired them via `source_patent_id`

### Changed

- **Analyze pipeline**: Uses hybrid search instead of pure vector similarity; adds a solution directions LLM call after patent search
- **Discover pipeline**: Passes patent titles, assignees, and IDs as context to idea generation prompt
- **CLI**: Patent examples in `analyze` rendered as Rich table (ID, Assignee, Title, Matched Principles); solution directions shown as numbered list; discover ideas table includes Source Patent column
- **Seed dataset**: `battery_patents.json` now includes `assignee` field (null for existing entries)

### Note

- Existing users need `triz-ai init --force` to pick up the new `assignee` column (no DB migrations)

## [0.6.0] - 2026-03-15

### Added

- **PyPI publishing**: `pip install triz-ai` now works — TRIZ data files bundled inside the package
- **GitHub CI workflow**: Test on push/PR, publish to PyPI on release or manual dispatch
- **`python-dotenv` dependency**: Now declared in `pyproject.toml` (was used but missing)
- **PyPI metadata**: Authors, license, classifiers, project URLs

### Changed

- **Zero-setup analyze**: `triz-ai analyze "problem"` works immediately without running `init` first; shows a tip to ingest patents when no patent examples are found
- **`init` command**: Now documented as only needed with `--force` to reset the database
- **Python >=3.12**: Lowered from >=3.14 for broader compatibility
- **TRIZ data location**: Moved from `data/triz/` to `src/triz_ai/data/` so data is included in pip installs

## [0.5.0] - 2026-03-15

### Added

- **Separate classify model**: Classification uses a smaller, faster model (`openrouter/nvidia/nemotron-3-nano-30b-a3b:free` by default) — configurable via `llm.classify_model` in config or `--classify-model` CLI flag on `ingest`

### Changed

- **Auto-classify on ingest**: Patents are now automatically classified through the TRIZ lens during ingestion — no separate classify step needed. The user journey simplifies from `init → ingest → classify → analyze/discover` to `init → ingest → analyze/discover`.
- **Removed `classify` CLI command**: Classification is now internal-only (called by `ingest` and available as an engine function). The `classify()` engine function remains for programmatic use.
- **Simplified `evolve` pipeline**: Removed the "batch classify unclassified patents" step from both `run_evolution()` and `run_parameter_evolution()` — patents arrive pre-classified from ingestion.
- **`matrix seed` documented as power-user command**: The matrix ships pre-seeded at 95.7% fill rate, so seeding is rarely needed.

## [0.4.0] - 2026-03-15

### Added

- **Hybrid matrix extension**: LLM-seeds missing contradiction matrix cells for parameters 40-50, boosting fill rate from 59.4% to 95.7% (~890 new cells)
- **`triz-ai matrix seed`**: One-time batch operation to populate missing matrix cells via LLM; `--force` to re-seed all 40-50 cells
- **`triz-ai matrix stats`**: Show matrix fill rate, patent observation counts, and top observed parameter pairs
- **Patent-observed matrix refinement**: Classifications now auto-record matrix observations; over time, empirical data from ≥3 patents refines/overrides LLM-seeded entries
- **`lookup_with_observations()`**: Merged lookup that scores principles by observation count with a bonus for static-matrix agreement, falling back to static-only when no store is available
- **`matrix_observations` DB table**: Stores (improving, worsening, principle_id, patent_id, confidence) associations from classified patents
- **`seed_matrix_prompt()`**: TRIZ-aware prompt template for matrix seeding with parameter lists, principle lists, and example rows

### Changed

- **Analyzer**: Now uses `lookup_with_observations()` for principle recommendations, merging static matrix with patent data when a store is available
- **Classifier**: Automatically records matrix observations on every classification that has a store and patent_id

## [0.3.0] - 2026-03-14

### Added

- **Progress bars**: Rich progress indicators for patent ingestion and evolution pipeline classification steps
- **User-friendly error messages**: Actionable guidance for common failures — authentication, rate limits, timeouts, connection errors, model not found
- **Auto-classify in discover**: `discover` command now automatically classifies unclassified patents in the domain before generating insights
- **Fuzzy domain matching**: `discover` and domain queries now match patents by domain field, title, or abstract (case-insensitive contains), so txt-ingested patents without a domain field are included

### Fixed

- **Suppressed litellm console noise**: No more red `Provider List` and `Give Feedback` lines polluting CLI output
- **Smart retry logic**: Only retries LLM calls on validation/parsing errors; auth, network, and rate limit errors are raised immediately with helpful messages instead of pointlessly retrying

## [0.2.0] - 2026-03-14

### Added

- **Prompt engineering**: Context-aware prompts that inject relevant TRIZ knowledge (principles, parameters, matrix data) into system prompts, keeping token budget under ~2K tokens per call
- **Free default models**: Both LLM and embeddings now default to free OpenRouter models — `stepfun/step-3.5-flash:free` for completions, `nvidia/llama-nemotron-embed-vl-1b-v2:free` for embeddings
- **Configurable embedding dimensions**: `embeddings.dimensions` config option (default 768) passed to embedding API calls
- **`.env` support**: API keys loaded from `.env` file via python-dotenv

### Changed

- **Python 3.14**: Bumped minimum Python version from 3.11 to 3.14 (latest stable)
- **Default LLM model**: Changed from `openrouter/google/gemini-2.5-flash` to `openrouter/stepfun/step-3.5-flash:free`
- **Default embedding model**: Changed from `ollama/nomic-embed-text` to `openrouter/nvidia/llama-nemotron-embed-vl-1b-v2:free` — eliminates Ollama dependency for getting started
- **LLM client**: `_complete()` method now uses `TypeVar` for proper generic return types (caught by ty type checker)

## [0.1.0] - 2026-03-14

### Added

- **CLI** (`triz-ai`): Typer-based CLI with 6 commands — `analyze`, `classify`, `discover`, `evolve`, `ingest`, `init`
- **Output formats**: All commands support `--format text|json|markdown` and `--model` override
- **TRIZ knowledge base**: 40 inventive principles, 39 engineering parameters, full 39x39 asymmetric contradiction matrix loaded from JSON data files
- **LLM client**: litellm wrapper with pydantic response validation and single-retry logic for malformed responses; supports any litellm-compatible model string
- **Patent store**: SQLite + sqlite-vec storage with vector similarity search (768-dim embeddings), patent CRUD, classification storage, and candidate principle tracking
- **Patent ingestion**: Support for `.txt`, `.pdf` (via pdfplumber), and `.json` batch formats with automatic embedding
- **Analysis engine**: Problem → contradiction extraction → matrix lookup → patent search → solution directions
- **Patent classifier**: Classify patents by TRIZ principles with confidence scoring
- **Discovery engine**: Aggregate principle usage by domain, identify underused principles, generate novel ideas
- **Idea evaluator**: Score ideas against prior art using vector similarity
- **Evolution pipeline**: Batch classify → filter low-confidence → LLM-based semantic clustering → propose candidate new principles
- **Interactive review**: Rich-formatted terminal UI for accepting/rejecting candidate principles
- **Configuration**: YAML config at `~/.triz-ai/config.yaml` with sensible defaults (model, embeddings, database path, evolution threshold)
- **Test suite**: 53 unit tests covering all modules with mocked LLM calls
- **Pre-commit hooks**: ruff (lint/format), ty (type check), validate-pyproject, security checks, fast pytest on pre-push
- **Sample data**: 5 sample patent fixtures (3 txt, 1 JSON batch with 3 patents) for testing and demos

[0.12.0]: https://github.com/flyersworder/triz-ai/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/flyersworder/triz-ai/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/flyersworder/triz-ai/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/flyersworder/triz-ai/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/flyersworder/triz-ai/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/flyersworder/triz-ai/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/flyersworder/triz-ai/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/flyersworder/triz-ai/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/flyersworder/triz-ai/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/flyersworder/triz-ai/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/flyersworder/triz-ai/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/flyersworder/triz-ai/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/flyersworder/triz-ai/releases/tag/v0.1.0
