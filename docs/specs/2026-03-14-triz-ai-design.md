# triz-ai: AI-Powered TRIZ Innovation Engine

## Overview

`triz-ai` is an open-source Python CLI tool and library that combines Altshuller's TRIZ methodology with AI and real patent data to analyze technical problems, generate inventive solutions, and discover new innovation principles from modern patents.

### What makes this different

- **Evolving principles and parameters** — Existing TRIZ+AI tools (AutoTRIZ, TRIZ Agents) use the static 40 principles and 39 parameters. `triz-ai` extends parameters to 50 (adding modern domains like security, sustainability, scalability) and uses AI to discover candidate new principles and parameters from modern patents, continuing Altshuller's original work.
- **Patent-grounded** — Every suggestion is backed by real patent evidence, not just LLM generation.
- **Open-source CLI** — Existing tools are academic papers. This is usable software anyone can `pip install`.

### Target audience (MVP)

Portfolio/demo piece — optimized for demo-ability, publishable insights, and showcasing AI engineering skills. Future iterations target inventors, R&D engineers, and patent professionals.

## Architecture

### Project structure

```
triz-ai/
├── src/
│   └── triz_ai/
│       ├── __init__.py             # Exports ResearchTool, run_stage_tools
│       ├── cli.py                  # CLI entry point (typer)
│       ├── config.py               # Config loading (--config / TRIZ_AI_CONFIG / ~/.triz-ai/config.yaml)
│       ├── tools.py                # ResearchTool dataclass + run_stage_tools() helper
│       ├── knowledge/
│       │   ├── __init__.py
│       │   ├── principles.py       # 40 TRIZ principles as structured data
│       │   ├── contradictions.py   # Contradiction matrix (39x39 core, extensible)
│       │   ├── matrix_builder.py   # LLM-seeds missing matrix cells (params 40-50)
│       │   ├── parameters.py       # 50 engineering parameters
│       │   ├── separation.py       # 4 separation principles for physical contradictions
│       │   ├── solutions.py        # 76 standard solutions (5 classes) for Su-Field
│       │   └── trends.py           # 8 evolution trends with stages
│       ├── engine/
│       │   ├── __init__.py
│       │   ├── router.py           # Problem classifier + IFR + RCA + dispatch
│       │   ├── ariz.py             # Deep ARIZ-85C 3-pass orchestrator
│       │   ├── analyzer.py         # Technical contradiction pipeline + search_patents + run_enrichment_tools
│       │   ├── physical.py         # Physical contradiction pipeline
│       │   ├── su_field.py         # Su-Field analysis pipeline
│       │   ├── function_analysis.py# Function analysis pipeline
│       │   ├── trimming.py         # Trimming analysis pipeline
│       │   ├── trends.py           # Evolution trends + system operator pipeline
│       │   ├── classifier.py       # Patent text -> TRIZ principle tags
│       │   ├── generator.py        # White space / idea generation
│       │   └── evaluator.py        # Idea scoring against prior art
│       ├── patents/
│       │   ├── __init__.py          # Exports PatentRepository, PatentStore, VectorStore, SqliteVecStore
│       │   ├── repository.py        # PatentRepository protocol (18 methods)
│       │   ├── store.py             # PatentStore: default SQLite-backed implementation
│       │   ├── vector.py            # VectorStore protocol + SqliteVecStore default
│       │   └── ingest.py            # Patent ingestion pipeline
│       ├── evolution/
│       │   ├── __init__.py
│       │   ├── pipeline.py         # Batch classification + trend detection
│       │   └── review.py           # Human review queue for candidates
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── client.py           # litellm wrapper (completions + embeddings)
│       │   └── prompts.py          # Prompt templates with TRIZ context injection
│       └── data/                   # Static TRIZ knowledge (JSON, bundled in package)
│           ├── principles.json     # 40 principles with sub-principles
│           ├── parameters.json     # 50 engineering parameters (1-39 classic + 40-50 modern)
│           ├── matrix.json         # Contradiction matrix (covers params 1-39)
│           ├── separation_principles.json  # 4 separation principles
│           ├── standard_solutions.json     # 76 standard solutions (5 classes)
│           └── evolution_trends.json       # 8 evolution trends with stages
├── tests/
├── pyproject.toml
└── README.md
```

### Key technology choices

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Package manager | uv | Fast, modern Python package management |
| CLI framework | typer | Auto-generated help, modern Python CLI |
| LLM integration | litellm | Unified interface to 100+ providers (OpenRouter, Ollama, Anthropic, OpenAI, Google, etc.) — handles completions and embeddings |
| Storage | SQLite + pluggable vector | Relational data via `PatentRepository` protocol (default: SQLite-backed `PatentStore`); vector search via `VectorStore` protocol (default: sqlite-vec). Both layers pluggable for Postgres, DynamoDB, etc. |
| Data models | pydantic | JSON schema validation, structured LLM output |
| Terminal UI | rich | Tables, progress bars, formatted output |
| PDF parsing | pypdfium2 | Lightweight PDF text extraction for patent documents |

## Error Handling

All external service failures (LLM providers, embedding services) raise user-friendly CLI errors with actionable guidance (e.g., "Ollama unreachable at localhost:11434 — is it running?"). litellm provides built-in exception types for common failures (rate limits, auth errors, timeouts). LLM responses are validated against pydantic schemas; malformed responses trigger a single retry with a stricter prompt, then fail with the raw response logged for debugging. No silent failures — every error surfaces to the user with context.

## TRIZ Knowledge Base

### Principles (40)

Each principle stored as structured data:

```python
class Principle(BaseModel):
    id: int              # 1-40
    name: str            # e.g., "Segmentation"
    description: str     # Core definition
    sub_principles: list[str]  # Specific techniques
    examples: list[str]  # Classic examples
    keywords: list[str]  # For text matching
```

Source data in `triz_ai/data/principles.json`, bundled inside the package and loaded into pydantic models at runtime (all loaders use `@lru_cache`).

### Engineering Parameters (50)

```python
class Parameter(BaseModel):
    id: int              # 1-50
    name: str            # e.g., "Weight of moving object"
    description: str
```

Parameters 1-39 are Altshuller's original set. Parameters 40-50 are modern extensions inspired by Mann's Matrix 2010, covering domains like function efficiency (40), harmful emissions (42), security (44), safety (45), sustainability (46), scalability (49), and aesthetics (50).

### Contradiction Matrix

- Asymmetric matrix: improving param A while worsening B != improving B while worsening A
- Core matrix covers parameters 1-39 (stored as JSON): the published classic matrix, with 1,248 filled cells and 234 that are blank in the original
- Each cell contains up to 4 recommended principle IDs
- Loaded as `dict[tuple[int, int], list[int]]` mapping `(improving, worsening) -> [principle_ids]`
- **Hybrid extension for params 40-50**: These 968 cells have no published data. They can be LLM-seeded via `triz-ai matrix seed`, then refined over time by patent-observed data
- `lookup_with_observations()` merges static matrix entries with patent observations (≥3 supporting patents required), scoring by observation count with a bonus for static-matrix agreement

### Candidate Principles (evolution output)

```python
class CandidatePrinciple(BaseModel):
    id: str              # "C1", "C2", ...
    name: str
    description: str
    evidence: list[str]  # Patent IDs supporting this
    confidence: float
    status: str          # pending_review | accepted | rejected
```

Accepted candidates are promoted alongside the original 40.

### Candidate Parameters (parameter evolution output)

```python
class CandidateParameter(BaseModel):
    id: str              # "P1", "P2", ...
    name: str
    description: str
    evidence: list[str]  # Patent IDs supporting this
    confidence: float
    status: str          # pending_review | accepted | rejected
```

Discovered when patents have contradictions that don't map well to the existing 50 parameters.

### Separation Principles (4)

For resolving physical contradictions: separation in time, space, scale, and upon condition. Each has specific techniques. Stored in `separation_principles.json`.

### Standard Solutions (76, 5 classes)

For Su-Field analysis. Organized by class (building/destroying/measuring Su-Field models, etc.). Stored in `standard_solutions.json`.

### Evolution Trends (8)

For technology evolution analysis: increasing ideality, energy conductivity, dynamization, transition to micro-level, etc. Each trend has numbered stages. Stored in `evolution_trends.json`.

## CLI Commands

### First-run workflow

No setup is required. `triz-ai analyze "problem"` works immediately — the database is auto-initialized on first use. For patent-backed examples, run `triz-ai ingest data/patents/` to seed the database. The `ingest` command automatically classifies each patent through the TRIZ lens during ingestion, so patents are ready for discovery and matrix observations immediately. The `init` command is only needed with `--force` to reset the database.

### `triz-ai analyze "problem description"`

The flagship command. Auto-classifies the problem and routes to the best TRIZ tool:

1. **IFR formulation** — Always starts with Ideal Final Result
2. **Context tools** — If research tools with `stages=["context"]` are provided, they run here and enrich `problem_text` for all downstream LLM calls
3. **Problem classification** — Classifier determines the best TRIZ method (or use `--method` to force one)
4. **Root cause analysis** — If classifier confidence < 0.4, RCA reformulates and re-classifies
5. **Pipeline dispatch** — Routes to one of 6 specialized pipelines:
   - `technical_contradiction` → contradiction extraction → matrix lookup → hybrid patent search → solution directions
   - `physical_contradiction` → opposing requirements → separation principles
   - `su_field` → substance-field model → 76 standard solutions
   - `function_analysis` → component decomposition → harmful/insufficient function identification
   - `trimming` → component cost assessment → trimming candidates → function redistribution
   - `trends` → evolution trend positioning → system operator → next-stage predictions
6. **Patent search** — All pipelines search for related patents (hybrid for contradictions, vector-only for others). Research tools with `stages=["search"]` run here alongside local DB.
7. **Solution directions** — LLM generates 2-3 concrete approaches
8. **Enrichment** — Research tools with `stages=["enrichment"]` run after solution generation. Results stored in `AnalysisResult.enrichment`.

#### Deep ARIZ-85C mode (`--deep`)

`analyze --deep` bypasses the router and runs a 3-pass ARIZ-85C orchestrator:

- **Pass 1** (deep_model): Deep reformulation → identifies both TCs (intensified), physical contradiction (macro+micro), IFR, resource inventory, and recommends 2-4 tools. Context-stage research tools enrich `problem_text` before this pass.
- **Pass 2** (base model): Runs 2-4 selected pipelines in parallel via `ThreadPoolExecutor`. Search and enrichment research tools run within each pipeline.
- **Pass 3** (deep_model): Verifies each candidate against IFR, scores ideality, synthesizes best elements.
- **Escape hatch**: If no candidate satisfies IFR, swaps TC1↔TC2 and re-runs Passes 2-3 once.

Flags: `--deep-model` for Passes 1 & 3, `--reasoning-effort` (low/medium/high), mutually exclusive with `--method`.

### Research tools (programmatic API)

`ResearchTool` dataclass allows developers to plug in additional data sources (web search, BigQuery, Arxiv, etc.) that participate at specific pipeline stages:

```python
@dataclass
class ResearchTool:
    name: str                                    # Identifier
    description: str                             # Shown to LLM in deep mode
    fn: Callable[[str, dict], list[dict]]         # (query, context) -> results
    stages: list[str] = field(default_factory=lambda: ["search"])
```

Three stages:
- **`"context"`** — Runs once before dispatch/reformulation. Returns `[{"content": "..."}]`. Text prepended to `problem_text`.
- **`"search"`** — Runs in `search_patents()`. Returns `[{"title": "...", "abstract": "..."}]`. Results deduplicated by title, tagged with `source` field.
- **`"enrichment"`** — Runs after solution generation. Returns `[{"title": "...", "content": "..."}]`. Stored in `AnalysisResult.enrichment`.

The `fn` receives a context dict with `{"stage": str}` plus stage-specific data (e.g., `principle_ids` for search, `solution_directions` for enrichment). Tool failures are logged and skipped. In deep mode, the LLM selects which tools to use based on their descriptions and stages.

### `triz-ai discover --domain "battery technology"`

White space analysis:

- Aggregates principle usage stats for patents in a domain
- Identifies underused principles
- Generates novel idea directions by applying underused principles to the domain
- Outputs a report with tables

### `triz-ai evolve`

The evolution pipeline (semi-automated):

- Patents are classified during ingestion, so no batch classify step is needed
- Patents with classification confidence below `evolution.review_threshold` (default 0.7) are flagged as "poorly mapped"
- Poorly-mapped patents are grouped by the LLM: their abstracts are sent to the LLM in batches with a prompt asking it to identify common inventive patterns that don't fit existing principles. This is LLM-based semantic clustering, not algorithmic clustering — simpler and more interpretable for MVP.
- Minimum 3 patents must share a pattern for the LLM to propose a candidate principle
- Candidates are added to the review queue
- `triz-ai evolve --review` for interactive accept/reject

#### Parameter evolution

`triz-ai evolve --parameters` runs a parallel pipeline for discovering candidate new engineering parameters:

- Same filter → cluster → propose flow as principle evolution
- Focuses on contradictions that map poorly to existing parameters (rather than principles)
- Proposes candidate parameters (IDs "P1", "P2", ...) stored in `candidate_parameters` table
- `triz-ai evolve --parameters --review` for interactive accept/reject

### `triz-ai matrix seed` / `triz-ai matrix stats` (power-user)

Matrix management commands (the cells for params 40-50 ship pre-seeded, 863 of 968, so `seed` is only needed for re-seeding):

- `triz-ai matrix seed` — LLM-seeds missing contradiction matrix cells (params 40-50 × all params). Blank classic cells are left alone. Batches by improving parameter with a progress bar. Validates principle IDs (1-40, max 4 per cell).
- `triz-ai matrix seed --force` — Re-seeds all cells involving params 40-50, overwriting existing entries.
- `triz-ai matrix stats` — Shows fill rate, patent observation counts, and top observed parameter pairs.

Classification automatically records matrix observations: each `classify` call inserts (improving, worsening, principle_id, patent_id, confidence) into `matrix_observations`. Over time, these observations refine the LLM-seeded entries — `lookup_with_observations()` merges both sources, requiring ≥3 patent observations to influence results.

### `triz-ai ingest <source>`

Patent data ingestion with auto-classification:

- Supports text files, PDFs, JSON batches
- Embeds and stores in local database
- Auto-classifies each patent through TRIZ lens (principle IDs, contradiction, confidence)
- Classification failures are logged but do not block ingestion
- Records matrix observations for each classified patent
- Future: bulk import from USPTO/Google Patents

### Output format

All commands support `--format` flag:
- `text` (default) — rich-formatted terminal output with colors and tables
- `json` — structured JSON to stdout for piping to other tools or future MCP/API wrapping
- `markdown` — raw markdown syntax to stdout for saving to files or embedding in docs

## Database Schema

SQLite for relational data, pluggable `VectorStore` for embeddings. Single file at `~/.triz-ai/patents.db` by default:

```sql
-- Raw patent data
CREATE TABLE patents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    abstract TEXT,
    claims TEXT,
    domain TEXT,
    filing_date TEXT,
    assignee TEXT,
    source TEXT  -- "curated" | "uspto" | "google_patents"
);

-- Vector embeddings for similarity search (managed by VectorStore)
-- Default SqliteVecStore creates this table; alternative backends (Chroma, Qdrant, pgvector)
-- manage their own storage externally.
CREATE VIRTUAL TABLE patent_embeddings USING vec0(
    patent_id TEXT PRIMARY KEY,
    embedding FLOAT[768]  -- dimension configurable; changing embedding model requires re-creating the DB
);

-- TRIZ classification results
CREATE TABLE classifications (
    patent_id TEXT REFERENCES patents(id),
    principle_ids JSON,        -- [1, 14, 35]
    contradiction JSON,        -- {"improving": 9, "worsening": 1}
    confidence REAL,
    classified_at TEXT,
    PRIMARY KEY (patent_id)
);

-- Evolution pipeline output: candidate principles
CREATE TABLE candidate_principles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    evidence_patent_ids JSON,  -- ["US123", "US456"]
    confidence REAL,
    status TEXT DEFAULT 'pending_review',
    created_at TEXT
);

-- Evolution pipeline output: candidate parameters
CREATE TABLE candidate_parameters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    evidence_patent_ids JSON,
    confidence REAL,
    status TEXT DEFAULT 'pending_review',
    created_at TEXT
);

-- Patent-observed matrix refinement: principle-contradiction associations from classified patents
CREATE TABLE matrix_observations (
    improving_param INTEGER NOT NULL,
    worsening_param INTEGER NOT NULL,
    principle_id INTEGER NOT NULL,
    patent_id TEXT NOT NULL,
    confidence REAL NOT NULL,
    observed_at TEXT,
    PRIMARY KEY (improving_param, worsening_param, principle_id, patent_id)
);
```

## LLM Integration

### litellm client

`llm/client.py` wraps litellm to provide a unified interface for both completions and embeddings. litellm supports 100+ providers through a single `completion()` and `embedding()` API — switching providers is just changing the model string.

Core LLM interactions:

1. **formulate_ifr**(problem_text) -> `{ideal_result, reasoning}` — Ideal Final Result
2. **classify_problem**(problem_text) -> `{primary_method, secondary_method, confidence, reformulated_problem}` — routes to pipeline
3. **analyze_root_cause**(problem_text) -> `{root_causes, reformulated_problem}` — triggered on low confidence
4. **extract_contradiction**(problem_text) -> `{improving_param, worsening_param, reasoning}`
5. **extract_physical_contradiction**(problem_text) -> `{property, requirement_a, requirement_b, separation_principles}`
6. **analyze_su_field**(problem_text) -> `{substances, field, problem_type, standard_solutions}`
7. **analyze_functions**(problem_text) -> `{components, functions, problem_functions, recommendations}`
8. **analyze_trimming**(problem_text) -> `{components, trimming_candidates, redistributed_functions}`
9. **analyze_trends**(problem_text) -> `{current_stage, trend_name, next_stages, predictions}`
10. **generate_solution_directions**(problem, params, principles, patents) -> `{directions: [...]}`
11. **deep_reformulate**(problem_text) -> `StructuredProblemModel` — ARIZ Pass 1
12. **verify_and_synthesize**(problem_model, candidates) -> `SolutionVerification` — ARIZ Pass 3
13. **classify_patent**(patent_text) -> `{principle_ids, contradiction, confidence, reasoning}`
14. **generate_ideas**(domain, underused_principles, existing_patents) -> `{ideas: [...]}`
15. **propose_candidate_principle**(patent_cluster) -> `{name, description, how_it_differs, confidence}`
16. **propose_candidate_parameter**(patent_cluster) -> `{name, description, how_it_differs, confidence}`
17. **seed_matrix_row**(improving, worsening_params) -> `{entries: [{improving, worsening, principles}]}` — fills missing contradiction matrix cells

Embeddings:

- `litellm.embedding(model, input)` handles all embedding calls
- Works with Ollama (`ollama/nomic-embed-text`), OpenAI, Cohere, etc.
- No separate embedding client needed

### Prompt strategy

- System prompt includes relevant TRIZ context (principles, parameters, matrix subset)
- JSON output schemas for reliable parsing
- Few-shot examples for consistency
- TRIZ knowledge injected into prompt rather than relying on LLM training data — ensures accuracy and includes evolved principles
- Token budget: only inject the relevant matrix row/column, relevant principles (not all 40), and parameter descriptions for the identified contradiction. Keeps system prompts under ~2K tokens.

### Model selection

- Default LLM: `openrouter/nvidia/nemotron-3-super-120b-a12b:free` (capable, free via OpenRouter)
- Default classify model: `openrouter/nvidia/nemotron-3-nano-30b-a3b:free` (smaller, for patent classification during ingest)
- Default embeddings: `openrouter/qwen/qwen3-embedding-8b` (768-dim)
- Configurable via config file, `--model` flag, or `--classify-model` flag
- Any litellm-supported model string works without code changes (e.g., `anthropic/claude-sonnet-4-6`, `ollama/llama3`, `openai/gpt-4o`)
- Deep mode: `--deep-model` for Passes 1 & 3 (reasoning model), `--reasoning-effort` (low/medium/high) translated across providers by litellm

## Configuration

Config path resolution (highest priority first):

1. `--config` CLI flag — `triz-ai --config /path/to/config.yaml analyze "..."`
2. `TRIZ_AI_CONFIG` environment variable — `export TRIZ_AI_CONFIG=/app/config.yaml`
3. `~/.triz-ai/config.yaml` (default)

Example config:

```yaml
llm:
  default_model: openrouter/nvidia/nemotron-3-super-120b-a12b:free
  classify_model: openrouter/nvidia/nemotron-3-nano-30b-a3b:free
  router_model: null       # defaults to classify_model
  deep_model: null         # defaults to default_model; for --deep Passes 1 & 3
  reasoning_effort: null   # low|medium|high for deep mode
  ssl_verify: true         # set to false for corporate proxies with internal CA certs

embeddings:
  model: openrouter/qwen/qwen3-embedding-8b
  dimensions: 768

database:
  path: ~/.triz-ai/patents.db
  backend: sqlite               # default; alternative: postgres, dynamodb, etc.
  vector_backend: sqlite-vec    # default; alternative backends plugged programmatically
  vector_options: {}            # backend-specific options (e.g., host, port for Qdrant)

evolution:
  auto_classify: true
  review_threshold: 0.7
```

API keys are set via environment variables following litellm conventions (e.g., `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). litellm reads these automatically — no key management code needed.

## Schema Versioning

MVP: no migrations. Schema changes require deleting and re-creating `patents.db` (`triz-ai init --force`). Post-MVP: add alembic or simple version-table-based migrations.

## Initial Dataset

MVP starts with a curated set of EV/battery patents (50-100). This is enough to demonstrate the full pipeline end-to-end. Expansion to USPTO/Google Patents bulk data is a future step via the `ingest` command.

## Future Extensions (Post-MVP)

- **MCP server** — wrap CLI as MCP tools for Claude Desktop integration
- **REST API** — FastAPI wrapper for web access
- **Web UI** — simple frontend for public demos
- **Bulk patent sources** — Google Patents via BigQuery, USPTO XML dumps
- **Scheduled pipeline** — cronjob on VPS for continuous patent ingestion and classification
- **Publishable reports** — auto-generated "TRIZ Evolution Reports" as blog content
