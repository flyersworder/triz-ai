"""LLM client wrapping litellm (optional) or openai for TRIZ operations."""

import copy
import json
import logging
import re
from collections.abc import Callable
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

import openai
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triz_ai.config import load_config
from triz_ai.llm.prompts import (
    check_ideas_prompt,
    classify_patent_prompt,
    classify_problem_prompt,
    cluster_patents_prompt,
    deep_reformulation_prompt,
    extract_contradiction_prompt,
    extract_physical_contradiction_prompt,
    function_analysis_prompt,
    generate_ideas_prompt,
    ideal_final_result_prompt,
    practical_directions_prompt,
    propose_candidate_parameter_prompt,
    propose_candidate_principle_prompt,
    root_cause_analysis_prompt,
    seed_matrix_prompt,
    solution_directions_prompt,
    solution_verification_prompt,
    su_field_analysis_prompt,
    trends_analysis_prompt,
    trimming_analysis_prompt,
    validate_observations_prompt,
)

if TYPE_CHECKING:
    from litellm import EmbeddingResponse, ModelResponse

    from triz_ai.engine.ariz import SynthesizedSolution

try:
    import litellm

    litellm.suppress_debug_info = True  # type: ignore[assignment]
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)
    HAS_LITELLM = True
except ImportError:
    HAS_LITELLM = False

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)

for _name in ("httpx", "httpx2"):
    logging.getLogger(_name).setLevel(logging.WARNING)


class TrizAIError(Exception):
    """User-facing error with actionable guidance."""


# Response models
class ExtractedContradiction(BaseModel):
    improving_param: int
    worsening_param: int
    reasoning: str
    confidence: float = 1.0

    @model_validator(mode="after")
    def _two_parameters(self) -> Self:
        if self.improving_param == self.worsening_param:
            raise ValueError(
                "the improving and the worsening parameter are the same, which is a "
                "physical contradiction (--method physical_contradiction)"
            )
        return self


class ContradictionPair(BaseModel):
    improving: int | None = None
    worsening: int | None = None


class PatentClassification(BaseModel):
    principle_ids: list[int]
    contradiction: ContradictionPair
    confidence: float
    reasoning: str


class Idea(BaseModel):
    idea: str
    principle_id: int
    reasoning: str
    source_patent_id: str | None = None


class IdeaBatch(BaseModel):
    ideas: list[Idea]


class SolutionDirection(BaseModel):
    title: str
    description: str
    principles_applied: list[str]


class SolutionDirectionBatch(BaseModel):
    directions: list[SolutionDirection]


class PracticalDirection(BaseModel):
    title: str
    description: str


class PracticalDirectionBatch(BaseModel):
    directions: list[PracticalDirection]


class CandidatePrincipleProposal(BaseModel):
    name: str
    description: str
    how_it_differs: str
    confidence: float


class CandidateParameterProposal(BaseModel):
    name: str
    description: str
    how_it_differs: str
    confidence: float


class MatrixEntry(BaseModel):
    improving: int
    worsening: int
    principles: list[int]


class MatrixSeedResult(BaseModel):
    entries: list[MatrixEntry]


class ValidatedPrinciple(BaseModel):
    principle_id: int
    confidence: float


class ObservationValidation(BaseModel):
    observation_id: str
    validated_principles: list[ValidatedPrinciple]


class ObservationValidationBatch(BaseModel):
    validations: list[ObservationValidation]


# --- Multi-tool routing models ---


class ProblemClassification(BaseModel):
    primary_method: str  # one of the 6 TRIZ methods
    secondary_method: str | None = None
    reasoning: str
    confidence: float
    reformulated_problem: str


class IdealFinalResult(BaseModel):
    ideal_result: str
    reasoning: str


class RootCauseAnalysis(BaseModel):
    root_causes: list[str]
    reformulated_problem: str
    reasoning: str


class SeparationPrinciple(BaseModel):
    id: int
    name: str
    technique: str


class PhysicalContradictionResult(BaseModel):
    property: str
    requirement_a: str
    requirement_b: str
    separation_type: str  # one of the 4 separation categories
    separation_principles: list[SeparationPrinciple]


class StandardSolution(BaseModel):
    id: str
    name: str
    applicability: str


class SuFieldResult(BaseModel):
    substances: list[str]
    field: str
    problem_type: str  # incomplete | harmful | inefficient
    standard_solutions: list[StandardSolution]


class FunctionComponent(BaseModel):
    name: str
    role: str


class FunctionRelation(BaseModel):
    subject: str
    action: str
    object: str
    type: str  # useful | harmful | insufficient | excessive


class ProblemFunction(BaseModel):
    subject: str
    action: str
    object: str
    problem: str


class FunctionAnalysisResult(BaseModel):
    components: list[FunctionComponent]
    functions: list[FunctionRelation]
    problem_functions: list[ProblemFunction]
    recommendations: list[str]


class TrimmingComponent(BaseModel):
    name: str
    function: str
    cost: str  # high | medium | low


class TrimmingCandidate(BaseModel):
    component: str
    reason: str
    rule: str  # A | B | C


class RedistributedFunction(BaseModel):
    # ``from`` is a Python keyword; alias maps it to the JSON key the prompt asks for.
    model_config = ConfigDict(populate_by_name=True)

    function: str
    from_: str = Field(alias="from")
    to: str


class TrimmingResult(BaseModel):
    components: list[TrimmingComponent]
    trimming_candidates: list[TrimmingCandidate]
    redistributed_functions: list[RedistributedFunction]


class TrendStage(BaseModel):
    trend_id: int
    trend_name: str
    stage: int
    stage_name: str


class NextStage(BaseModel):
    stage: int
    name: str
    description: str


class TrendsResult(BaseModel):
    current_stage: TrendStage
    trend_name: str
    next_stages: list[NextStage]
    predictions: list[str]


# Exception types that would hit every other call as well
_UNAVAILABLE_ERRORS = (
    "AuthenticationError",
    "PermissionDeniedError",
    "RateLimitError",
    "BudgetExceededError",
    "Timeout",
    "APIConnectionError",
    "ServiceUnavailableError",
    "NotFoundError",
)


def _is_budget_rejected(e: Exception) -> bool:
    """Whether the provider refused the request because the output budget is too large.

    Every provider words this differently, but all name the parameter or the tokens.
    402 is a balance that cannot cover the reserved budget.
    """
    if getattr(e, "status_code", None) not in (400, 402):
        return False
    return bool(re.search(r"max\w*[ _]?tokens|(completion|output) tokens", str(e), re.IGNORECASE))


def _friendly_error(e: Exception) -> TrizAIError:
    """Convert LLM provider exceptions to user-friendly error messages."""
    error_str = str(e)
    error_type = type(e).__name__

    # Before the "NotFoundError" match below, which ModuleNotFoundError contains.
    if isinstance(e, ImportError):
        return TrizAIError(f"A required package is missing: {e}")
    # By type only: the status codes matched below can also occur in other messages.
    unavailable = any(name in error_type for name in _UNAVAILABLE_ERRORS)
    error_class = ProviderUnavailableError if unavailable else TrizAIError
    if "AuthenticationError" in error_type or "401" in error_str:
        return error_class(
            "Authentication failed. Check your API key:\n"
            "  1. Add OPENROUTER_API_KEY=your-key to .env file\n"
            "  2. Or set api_key in ~/.triz-ai/config.yaml\n"
            "  3. Or export OPENROUTER_API_KEY=your-key"
        )
    if "RateLimitError" in error_type or "429" in error_str:
        return error_class(
            "Rate limit exceeded. Wait a moment and try again, "
            "or switch to a different model with --model."
        )
    if "Timeout" in error_type:
        return error_class(
            "Request timed out. The LLM provider may be slow or unreachable. "
            "Check your network or try a different model with --model."
        )
    if "APIConnectionError" in error_type or "Connection" in error_str:
        return error_class(
            "Cannot connect to LLM provider. Check your network connection.\n"
            "If using Ollama, make sure it's running: ollama serve"
        )
    if "NotFoundError" in error_type or "404" in error_str:
        return error_class(
            "Model not found. Check your model name in config.\n"
            "  Current model may not be available on your provider."
        )
    return error_class(f"LLM request failed: {e}")


def _strictify_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Transform a pydantic JSON Schema into OpenAI strict-mode shape.

    Strict structured-output schemas require, on every object:
      - ``additionalProperties: false``
      - every property listed in ``required`` (optional pydantic fields express
        nullability via ``anyOf`` with ``"type": "null"``, not by being absent)

    They also forbid ``default`` keys anywhere in the schema. Returns a fresh
    deep copy — callers may reuse the input dict.

    Walks ``$defs`` separately so nested type definitions are strictified too.

    Limitation: OpenAI strict mode supports ``anyOf`` (which pydantic uses for
    ``X | None`` nullability) but has caveats around ``oneOf`` and ``allOf``.
    This helper walks into them and applies the object-level rules to their
    branches, but it does not rewrite the keywords themselves. None of the
    current response models in ``triz-ai`` emit ``oneOf``/``allOf`` (verified
    by ``test_no_oneof_or_allof_in_response_models``); a future model that
    adds ``Annotated[X | Y, Discriminator(...)]`` may need additional handling.
    """
    out = copy.deepcopy(schema)

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                props = node.get("properties")
                if isinstance(props, dict) and props:
                    node["required"] = list(props.keys())
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(out)
    for d in out.get("$defs", {}).values():
        _walk(d)
    return out


# Real descriptions have hundreds of characters; "..." or "TBD" has almost none.
_MIN_DESCRIPTION_CHARS = 20


def _with_text[S: (SolutionDirection, SynthesizedSolution)](solutions: list[S]) -> list[S]:
    """Drop solutions whose description is only a placeholder, such as "...".

    The JSON schema cannot catch these, because "..." is a valid string.
    """
    kept = [
        s for s in solutions if sum(c.isalnum() for c in s.description) >= _MIN_DESCRIPTION_CHARS
    ]
    if len(kept) < len(solutions):
        logger.warning("Dropped %d suggestion(s) without text", len(solutions) - len(kept))
    return kept


def _principle_parts(name: str) -> set[str]:
    """The names in a principle: "7. Nested doll/Nesting (of cells)" -> nested doll, nesting."""
    name = re.sub(r"^\W*(principle\b)?\W*", "", name.casefold())
    name = re.sub(r"^\d+\W+(?=\w)", "", name)  # a number alone is a name too
    name = re.split(r"\s*[(:,;]|\s[-–—]\s", name)[0]
    return {part.strip() for part in name.split("/") if part.strip()}


def _same_principle(name: str, known: list[str]) -> str | None:
    """The known principle that a model means: the same name if there is one, or a similar one.

    Different principles can have the same short name, such as "Separation in time: ...".
    """
    exact = [k for k in known if k.strip().casefold() == name.strip().casefold()]
    similar = [k for k in known if _principle_parts(k) & _principle_parts(name)]
    return next(iter(exact + similar), None)


def _is_retryable(e: Exception) -> bool:
    """Check if an error is worth retrying with a stricter prompt.

    Only retry on validation/parsing errors, not auth/network/rate issues.
    """
    error_type = type(e).__name__
    non_retryable = {
        "AuthenticationError",
        "RateLimitError",
        "APIConnectionError",
        "Timeout",
        "NotFoundError",
        "BudgetExceededError",
        # Retrying under the same output budget overruns it again -- and pass 3
        # costs 70-200s per attempt, so the retry is pure waste.
        "TruncatedResponseError",
    }
    return not any(name in error_type for name in non_retryable)


class ProviderUnavailableError(TrizAIError):
    """The provider cannot be used right now, so other calls would fail too."""


class TruncatedResponseError(TrizAIError):
    """The model hit its output budget before finishing the JSON object.

    Distinct from a malformed response: retrying under the same budget cannot
    help, so `_is_retryable` refuses it rather than burning a second expensive
    call on a guaranteed failure.
    """


def _raise_if_truncated(response, model: str, max_tokens: int | None) -> None:
    """Turn an output-budget overrun into an error that names the budget.

    Without this the failure surfaces as `json.JSONDecodeError` -- and when the
    model reasons inside the content field it spends the entire budget before
    emitting any JSON, so the message is "Expecting value: line 1 column 1
    (char 0)", which points at malformed JSON rather than at a token limit.
    """
    try:
        finish_reason = response.choices[0].finish_reason
    except (AttributeError, IndexError):  # pragma: no cover - defensive
        return
    if finish_reason != "length":
        return
    used = getattr(getattr(response, "usage", None), "completion_tokens", None)
    budget = (
        f"{max_tokens} tokens" if max_tokens is not None else "the model's default output limit"
    )
    raise TruncatedResponseError(
        f"{model} hit its output budget ({budget}"
        + (f", used {used}" if used else "")
        + ") before completing the JSON response.\n"
        "Raise the output budget for this call, or use a less verbose model.\n"
        "  - ARIZ deep mode passes 1 and 3: llm.deep_max_output_tokens in ~/.triz-ai/config.yaml\n"
        "  - Classification and validation calls have a fixed budget of "
        f"{_SHORT_ANSWER_TOKENS} tokens; use a\n"
        "    model that reasons less (or a lower reasoning effort) for those roles.\n"
        "Models that emit reasoning into the response body spend the budget before\n"
        "any JSON appears, which is why this can look like a JSON parse failure."
    )


# Output budget for classification and validation. The answers are short, but the
# default models reason first and that counts too: at 1024 tokens, 7 of 10 patents
# and every validation failed. Only tokens actually used are billed.
_SHORT_ANSWER_TOKENS = 8192
# Below this, lowering a rejected budget further cannot produce a usable answer
_MIN_OUTPUT_TOKENS = 1024

# Limits on the evidence in the solution prompt: about 1,500 tokens in total.
_MAX_EVIDENCE_ITEMS = 6
_MAX_EVIDENCE_CHARS = 1000
_MAX_CLUSTER_CHARS = 2000


def _one_line(value: object, limit: int) -> str:
    """Shorten text from outside and keep it from starting a new prompt section."""
    text = " ".join(str(value or "").split())
    return text[:limit] + "…" if len(text) > limit else text


def _format_evidence(examples: list[dict]) -> str:
    """Format patents and research results for the solution prompt.

    Sources take turns, so a full patent search cannot push out web results. A
    source with few results leaves its remaining turns to the others.
    """
    by_source: dict[str, list[dict]] = {}
    for example in examples:
        by_source.setdefault(example.get("source") or "Patent", []).append(example)
    turns = zip_longest(*by_source.values())
    chosen = [example for turn in turns for example in turn if example is not None]

    lines = []
    for example in chosen[:_MAX_EVIDENCE_ITEMS]:
        source = _one_line(example.get("source") or "Patent", 50)
        line = f"- {source}: {_one_line(example['title'], 200)}"
        if assignee := _one_line(example.get("assignee"), 100):
            line += f" ({assignee})"
        if text := _one_line(example.get("abstract"), _MAX_EVIDENCE_CHARS):
            line += f" — {text}"
        lines.append(line)
    return "\n".join(lines)


class LLMClient:
    def __init__(self, model: str | None = None, classify_model: str | None = None):
        config = load_config()
        self.model = model or config.llm.default_model
        self.classify_model = classify_model or config.llm.classify_model
        self.api_base = config.llm.api_base
        self.api_key = config.llm.api_key
        self.ssl_verify = config.llm.ssl_verify
        self.request_timeout = config.llm.request_timeout
        self.deep_request_timeout = config.llm.deep_request_timeout
        self.deep_max_output_tokens = config.llm.deep_max_output_tokens
        self.max_retries = config.llm.max_retries
        self.embedding_request_timeout = config.embeddings.request_timeout
        self.embedding_model = config.embeddings.model
        self.embedding_dimensions = config.embeddings.dimensions
        self.embedding_api_base = config.embeddings.api_base
        self.embedding_api_key = config.embeddings.api_key
        # Lazily-created openai clients for the non-litellm path
        self._openai_client: openai.OpenAI | None = None
        self._openai_embedding_client: openai.OpenAI | None = None

    def _build_openai_client(
        self,
        api_base: str | None,
        api_key: str | None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> openai.OpenAI:
        """Build an OpenAI client for direct API access (no litellm).

        Timeout and retries are set on the client so every call through it is
        bounded; the SDK otherwise retries twice on its own, which silently
        triples the wall clock a caller thinks it asked for.
        """
        client_kwargs: dict = {
            "timeout": self.request_timeout if timeout is None else timeout,
            "max_retries": self.max_retries if max_retries is None else max_retries,
        }
        if api_base:
            client_kwargs["base_url"] = api_base
        if api_key:
            client_kwargs["api_key"] = api_key
        if not self.ssl_verify:
            # The SDK's own wrapper: httpx in openai 1.x/2.x, httpx2 in 3.x.
            client_kwargs["http_client"] = openai.DefaultHttpxClient(verify=False)
        return openai.OpenAI(**client_kwargs)

    def _get_openai_client(self) -> openai.OpenAI:
        """Get or create cached openai client for completions."""
        if self._openai_client is None:
            self._openai_client = self._build_openai_client(self.api_base, self.api_key)
        return self._openai_client

    def _get_openai_embedding_client(self) -> openai.OpenAI:
        """Get or create cached openai client for embeddings."""
        if self._openai_embedding_client is None:
            self._openai_embedding_client = self._build_openai_client(
                self.embedding_api_base,
                self.embedding_api_key,
                timeout=self.embedding_request_timeout,
            )
        return self._openai_embedding_client

    def _litellm_completion_kwargs(self) -> dict:
        """Build optional kwargs for litellm.completion."""
        kwargs: dict = {
            "timeout": self.request_timeout,
            "num_retries": self.max_retries,
        }
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if not self.ssl_verify:
            # litellm applies its own `num_retries` on top of whatever the client
            # does, so a retrying client would multiply the bound rather than add
            # to it -- (num_retries + 1) * (max_retries + 1) attempts.
            kwargs["client"] = self._build_openai_client(
                self.api_base, self.api_key, max_retries=0
            )
        return kwargs

    def _litellm_embedding_kwargs(self) -> dict:
        """Build optional kwargs for litellm.embedding.

        `num_retries` is passed for completeness but litellm.embedding ignores it
        and retries ~3 times regardless, so the effective bound is
        `embeddings.request_timeout * 3`. That is why it defaults far lower than
        `llm.request_timeout`.
        """
        kwargs: dict = {
            "timeout": self.embedding_request_timeout,
            "num_retries": self.max_retries,
        }
        if self.embedding_api_base:
            kwargs["api_base"] = self.embedding_api_base
        if self.embedding_api_key:
            kwargs["api_key"] = self.embedding_api_key
        if not self.ssl_verify:
            kwargs["client"] = self._build_openai_client(
                self.embedding_api_base,
                self.embedding_api_key,
                timeout=self.embedding_request_timeout,
                max_retries=0,
            )
        return kwargs

    def _require_api_base(self, for_embeddings: bool = False) -> None:
        """Raise if litellm is not installed and api_base is not configured."""
        if HAS_LITELLM:
            return
        api_base = self.embedding_api_base if for_embeddings else self.api_base
        if not api_base:
            config_key = "embeddings.api_base" if for_embeddings else "llm.api_base"
            raise TrizAIError(
                "No LLM backend available. Either:\n"
                "  1. Install litellm for direct provider access:\n"
                "     uv add triz-ai[litellm]  (or: pip install triz-ai[litellm])\n"
                f"  2. Set {config_key} in ~/.triz-ai/config.yaml to point to an\n"
                "     OpenAI-compatible endpoint (e.g. a litellm gateway)."
            )

    def _complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        retry: bool = True,
        model: str | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        timeout: float | None = None,
    ) -> T:
        """Call LLM and validate response against pydantic model.

        Output shape is enforced server-side via ``response_format={"type":
        "json_schema", strict: True}`` (since 0.18.0) — the strictified schema
        from :func:`_strictify_schema` is the wire contract, translated to
        provider-native mechanisms (Anthropic tool-use, etc.) by LiteLLM.
        Pydantic validation runs as a post-response sanity check; on the rare
        malformed response that slips past server-side enforcement, the call
        retries once with a stricter prompt (the same strictified schema
        repeated textually), then fails. Auth/network errors are raised
        immediately without retry.

        Uses litellm if installed (supports any provider), otherwise falls
        back to the openai SDK (requires api_base pointing to an
        OpenAI-compatible endpoint such as a litellm gateway).

        Args:
            model: Optional model override (defaults to self.model).
            max_tokens: Optional max output tokens (useful for structured
                responses to avoid reserving large output windows). Sent on
                the wire as ``max_completion_tokens``; for reasoning models
                the budget includes reasoning tokens.
            reasoning_effort: Optional reasoning effort level for reasoning
                models (low/medium/high). Passed to litellm which translates
                across providers (Anthropic, OpenAI o-series, DeepSeek, etc.).
        """
        self._require_api_base()
        use_model = model or self.model
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "schema": _strictify_schema(response_model.model_json_schema()),
                "strict": True,
            },
        }

        try:
            if HAS_LITELLM:
                kwargs = self._litellm_completion_kwargs()
                if timeout is not None:
                    kwargs["timeout"] = timeout
                if max_tokens is not None:
                    # Not `max_tokens`: newer OpenAI models reject it, and litellm
                    # forwards it verbatim for any model missing from its registry.
                    # litellm maps this name to each provider's own (Anthropic
                    # `max_tokens`, Gemini `max_output_tokens`, ...).
                    kwargs["max_completion_tokens"] = max_tokens
                if reasoning_effort is not None:
                    kwargs["reasoning_effort"] = reasoning_effort
                # Non-streaming sync call: always a ModelResponse at runtime. The
                # stub's union also covers stream=True and the async variant.
                response = cast(
                    "ModelResponse",
                    litellm.completion(
                        model=use_model,
                        messages=messages,
                        response_format=response_format,
                        **kwargs,
                    ),
                )
                _raise_if_truncated(response, use_model, max_tokens)
                raw = response.choices[0].message.content
            else:
                client = self._get_openai_client()
                oai_kwargs: dict = {
                    "model": use_model,
                    "messages": messages,
                    "response_format": response_format,
                }
                if timeout is not None:
                    oai_kwargs["timeout"] = timeout
                if max_tokens is not None:
                    oai_kwargs["max_completion_tokens"] = max_tokens
                if reasoning_effort is not None:
                    oai_kwargs["reasoning_effort"] = reasoning_effort
                response = client.chat.completions.create(**oai_kwargs)
                _raise_if_truncated(response, use_model, max_tokens)
                raw = response.choices[0].message.content

            if raw is None:
                # A refusal or empty reply; retryable like any malformed response.
                raise ValueError(f"{use_model} returned no message content")
            data = json.loads(raw)
            return response_model.model_validate(data)
        except Exception as e:
            if max_tokens and max_tokens // 2 >= _MIN_OUTPUT_TOKENS and _is_budget_rejected(e):
                # Budgets are sized for reasoning models; some models allow less.
                logger.info("%s rejected a budget of %d tokens, halving it", use_model, max_tokens)
                return self._complete(
                    system_prompt,
                    user_prompt,
                    response_model,
                    retry=retry,
                    model=use_model,
                    max_tokens=max_tokens // 2,
                    reasoning_effort=reasoning_effort,
                    timeout=timeout,
                )
            if retry and _is_retryable(e):
                logger.debug("First attempt failed (%s), retrying with stricter prompt", e)
                # Use the same strictified schema as the wire contract — otherwise
                # the text hint contradicts the server-side strict_json_schema
                # (e.g. `default: null` in the raw form, forbidden in strict).
                strict_system = (
                    system_prompt
                    + "\n\nIMPORTANT: You MUST respond with valid JSON matching this exact"
                    f" schema: {_strictify_schema(response_model.model_json_schema())}"
                )
                return self._complete(
                    strict_system,
                    user_prompt,
                    response_model,
                    retry=False,
                    model=use_model,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    # Must carry the caller's bound. Dropping it sends a deep-mode
                    # rescue attempt back to the ordinary 120s request_timeout --
                    # and this retry is precisely what saves a slow pass 3.
                    timeout=timeout,
                )
            raise _friendly_error(e) from e

    def extract_contradiction(self, problem_text: str) -> ExtractedContradiction:
        """Extract technical contradiction from problem description."""
        return self._complete(
            extract_contradiction_prompt(),
            problem_text,
            ExtractedContradiction,
        )

    def classify_patent(self, patent_text: str) -> PatentClassification:
        """Classify a patent by TRIZ principles.

        Uses the classify_model (smaller/cheaper) instead of the default model.
        The token limit avoids reserving the whole output window on pay-per-token models.
        """
        return self._complete(
            classify_patent_prompt(),
            patent_text,
            PatentClassification,
            model=self.classify_model,
            max_tokens=_SHORT_ANSWER_TOKENS,
        )

    def validate_observations(
        self,
        observations: list[dict],
        improving_param: int,
        improving_name: str,
        worsening_param: int,
        worsening_name: str,
        principle_ids: list[int],
    ) -> ObservationValidationBatch:
        """Validate whether search observations support recommended principles."""
        from triz_ai.knowledge.principles import load_principles

        all_principles = {p.id: p.name for p in load_principles()}
        principle_names = [f"{pid}: {all_principles.get(pid, 'Unknown')}" for pid in principle_ids]

        obs_text = "\n---\n".join(
            f"ID: {o['id']}\n"
            f"Title: {_one_line(o['title'], 200)}\n"
            f"Snippet: {_one_line(o.get('snippet'), _MAX_EVIDENCE_CHARS) or 'N/A'}"
            for o in observations
        )

        user_prompt = (
            f"Contradiction: improving '{improving_name}' (param {improving_param}) "
            f"worsens '{worsening_name}' (param {worsening_param}).\n\n"
            f"Recommended principles: {', '.join(principle_names)}\n\n"
            f"Search results to validate:\n{obs_text}"
        )

        return self._complete(
            validate_observations_prompt(),
            user_prompt,
            ObservationValidationBatch,
            max_tokens=_SHORT_ANSWER_TOKENS,
        )

    def generate_solution_directions(
        self,
        problem_text: str,
        improving_param: str,
        worsening_param: str,
        principles: list[dict],
        patent_examples: list[dict],
    ) -> SolutionDirectionBatch:
        """Generate concrete solution directions from TRIZ analysis."""
        principles_text = "\n".join(f"- {p['name']}: {p['description']}" for p in principles)
        evidence = _format_evidence(patent_examples)
        evidence_text = f"\n\nRelated patents and search results:\n{evidence}" if evidence else ""

        user_prompt = (
            f"Problem: {problem_text}\n\n"
            f"Contradiction: Improving '{improving_param}' worsens '{worsening_param}'\n\n"
            f"Recommended TRIZ principles:\n{principles_text}"
            f"{evidence_text}\n\n"
            "Generate 2-3 concrete solution directions."
        )
        return self._directions_with_text(
            lambda: (
                self._complete(
                    solution_directions_prompt(), user_prompt, SolutionDirectionBatch
                ).directions
            )
        )

    def practical_directions(self, problem_text: str) -> SolutionDirectionBatch:
        """Generate the solutions an experienced engineer would suggest, without TRIZ."""

        def ask() -> list[SolutionDirection]:
            batch = self._complete(
                practical_directions_prompt(), f"Problem: {problem_text}", PracticalDirectionBatch
            )
            return [
                SolutionDirection(title=d.title, description=d.description, principles_applied=[])
                for d in batch.directions
            ]

        return self._directions_with_text(ask)

    def _directions_with_text(
        self, ask: Callable[[], list[SolutionDirection]]
    ) -> SolutionDirectionBatch:
        """Drop suggestions without a description. If none is left, ask once more."""
        for _ in range(2):
            if directions := _with_text(ask()):
                return SolutionDirectionBatch(directions=directions)
        raise TrizAIError(
            f"{self.model} returned no usable suggestions twice. Try again, or use another model."
        )

    def check_ideas(
        self,
        problem_text: str,
        ideas: list[SolutionDirection],
        avoid: list[SolutionDirection] | None = None,
    ) -> SolutionDirectionBatch:
        """Check whether ideas can work, and repair or replace those that cannot.

        Ideas that repeat a solution in `avoid` are replaced too.
        """
        known = list(dict.fromkeys(name for idea in ideas for name in idea.principles_applied))
        listed = "\n\n".join(
            f"{i}. {idea.title}: {idea.description}\n"
            f"TRIZ principles: {', '.join(idea.principles_applied) or 'none'}"
            for i, idea in enumerate(ideas, 1)
        )
        if avoid:
            listed += "\n\nAlready suggested:\n" + "\n".join(
                f"- {other.title}: {other.description}" for other in avoid
            )
        for _ in range(2):
            batch = self._complete(
                check_ideas_prompt(avoid=bool(avoid)),
                f"Problem: {problem_text}\n\nIdeas:\n{listed}",
                SolutionDirectionBatch,
            )
            batch.directions = _with_text(batch.directions)
            if batch.directions and len(batch.directions) >= len(ideas):
                break
        else:
            raise TrizAIError(f"{self.model} lost ideas in the check twice.")
        for direction in batch.directions:
            # Models shorten names, number them, explain them, or invent some
            meant = {_same_principle(name, known) for name in direction.principles_applied}
            direction.principles_applied = [k for k in known if k in meant]
        return batch

    def generate_ideas(
        self,
        domain: str,
        underused_principles: list[dict],
        existing_patents: list[str],
    ) -> IdeaBatch:
        """Generate novel ideas using underused principles."""
        principles_text = "\n".join(
            f"- Principle {p['id']}: {p['name']} — {p['description']}"
            for p in underused_principles
        )
        patents_text = "\n".join(f"- {p}" for p in existing_patents[:10])

        user_prompt = (
            f"Domain: {domain}\n\n"
            f"Underused TRIZ principles in this domain:\n{principles_text}\n\n"
            f"Existing patents in this domain:\n{patents_text}\n\n"
            f"Generate 3-5 novel ideas applying these underused principles to {domain}."
        )
        return self._complete(generate_ideas_prompt(), user_prompt, IdeaBatch)

    def propose_candidate_parameter(self, patent_cluster: list[str]) -> CandidateParameterProposal:
        """Propose a candidate new engineering parameter from a cluster of patents."""
        patents_text = "\n---\n".join(_one_line(p, _MAX_CLUSTER_CHARS) for p in patent_cluster)
        return self._complete(
            propose_candidate_parameter_prompt(),
            patents_text,
            CandidateParameterProposal,
        )

    def propose_candidate_principle(self, patent_cluster: list[str]) -> CandidatePrincipleProposal:
        """Propose a candidate new TRIZ principle from a cluster of patents."""
        patents_text = "\n---\n".join(_one_line(p, _MAX_CLUSTER_CHARS) for p in patent_cluster)
        return self._complete(
            propose_candidate_principle_prompt(),
            patents_text,
            CandidatePrincipleProposal,
        )

    def seed_matrix_row(self, improving: int, worsening_params: list[int]) -> MatrixSeedResult:
        """Seed missing matrix cells for an improving parameter via LLM."""
        from triz_ai.knowledge.contradictions import load_matrix
        from triz_ai.knowledge.parameters import get_parameter

        imp_param = get_parameter(improving)
        imp_name = imp_param.name if imp_param else f"Parameter {improving}"

        wp_dicts = []
        for wid in worsening_params:
            wp = get_parameter(wid)
            wp_dicts.append({"id": wid, "name": wp.name if wp else f"Parameter {wid}"})

        # Build 3 example rows from existing matrix
        matrix = load_matrix()
        example_rows: list[str] = []
        for (imp_id, wor_id), principles in matrix.items():
            if len(example_rows) >= 3:
                break
            example_rows.append(
                f'{{"improving": {imp_id}, "worsening": {wor_id}, "principles": {principles}}}'
            )

        prompt = seed_matrix_prompt(improving, imp_name, wp_dicts, example_rows)
        user_msg = f"Fill matrix row for improving parameter {improving}: {imp_name}"
        return self._complete(prompt, user_msg, MatrixSeedResult)

    def classify_problem(
        self, problem_text: str, model: str | None = None
    ) -> "ProblemClassification":
        """Classify a problem into the appropriate TRIZ analysis method."""
        use_model = model or self.classify_model
        return self._complete(
            classify_problem_prompt(),
            problem_text,
            ProblemClassification,
            model=use_model,
            max_tokens=_SHORT_ANSWER_TOKENS,
        )

    def formulate_ifr(self, problem_text: str) -> "IdealFinalResult":
        """Formulate the Ideal Final Result for a problem."""
        return self._complete(
            ideal_final_result_prompt(),
            problem_text,
            IdealFinalResult,
        )

    def analyze_root_cause(self, problem_text: str) -> "RootCauseAnalysis":
        """Trace a vague problem to its root cause and reformulate."""
        return self._complete(
            root_cause_analysis_prompt(),
            problem_text,
            RootCauseAnalysis,
        )

    def extract_physical_contradiction(self, problem_text: str) -> "PhysicalContradictionResult":
        """Extract physical contradiction and recommend separation principles."""
        return self._complete(
            extract_physical_contradiction_prompt(),
            problem_text,
            PhysicalContradictionResult,
        )

    def analyze_su_field(self, problem_text: str) -> "SuFieldResult":
        """Analyze a problem using Su-Field modeling."""
        return self._complete(
            su_field_analysis_prompt(),
            problem_text,
            SuFieldResult,
        )

    def analyze_functions(self, problem_text: str) -> "FunctionAnalysisResult":
        """Perform function analysis on a system."""
        return self._complete(
            function_analysis_prompt(),
            problem_text,
            FunctionAnalysisResult,
        )

    def analyze_trimming(self, problem_text: str) -> "TrimmingResult":
        """Analyze a system for trimming opportunities."""
        return self._complete(
            trimming_analysis_prompt(),
            problem_text,
            TrimmingResult,
        )

    def analyze_trends(self, problem_text: str) -> "TrendsResult":
        """Analyze technology evolution trends for a system."""
        return self._complete(
            trends_analysis_prompt(),
            problem_text,
            TrendsResult,
        )

    def deep_reformulate(
        self,
        problem_text: str,
        model: str | None = None,
        reasoning_effort: str | None = None,
        research_tool_descriptions: list[dict] | None = None,
    ):
        """Deep ARIZ-85C reformulation (Pass 1).

        Args:
            model: Optional model override for this pass (e.g. a reasoning model).
            reasoning_effort: Optional effort level (low/medium/high).
            research_tool_descriptions: Optional list of {"name", "description"} dicts
                for available research tools. Included in prompt so LLM can recommend
                which to use.
        """
        from triz_ai.engine.ariz import StructuredProblemModel

        return self._complete(
            deep_reformulation_prompt(research_tool_descriptions=research_tool_descriptions),
            problem_text,
            StructuredProblemModel,
            model=model,
            max_tokens=self.deep_max_output_tokens,
            reasoning_effort=reasoning_effort,
            # Deep passes are far heavier than a normal completion, so they get
            # their own bound; the ordinary request_timeout would cut them off.
            timeout=self.deep_request_timeout,
        )

    def verify_and_synthesize(
        self,
        problem_model,
        candidates: list[dict],
        model: str | None = None,
        reasoning_effort: str | None = None,
    ):
        """Verify candidates against IFR and synthesize (Pass 3).

        Args:
            model: Optional model override for this pass (e.g. a reasoning model).
            reasoning_effort: Optional effort level (low/medium/high).
        """
        from triz_ai.engine.ariz import SolutionVerification

        # Build user prompt with full per-direction context so Pass 3 can
        # cluster near-duplicates across methods (concordance signal) rather
        # than receive a lossy title-only summary.
        candidate_summaries = []
        for c in candidates:
            dirs = c.get("solution_directions", [])
            if dirs:
                dir_lines = []
                for d in dirs:
                    title = d.get("title", "")
                    desc = d.get("description", "")
                    principles = d.get("principles_applied", []) or []
                    principles_str = ", ".join(principles) if principles else "—"
                    dir_lines.append(
                        f"  - Title: {title}\n"
                        f"    Description: {desc}\n"
                        f"    Principles: {principles_str}"
                    )
                directions_block = "Solution directions:\n" + "\n".join(dir_lines)
            else:
                directions_block = "Solution directions: (none)"
            summary = (
                f"Method: {c['method']}\n"
                f"Reasoning: {c.get('reasoning', 'N/A')}\n"
                f"{directions_block}"
            )
            candidate_summaries.append(summary)

        tc1_desc = problem_model.technical_contradiction_1.intensified_description
        tc2_desc = problem_model.technical_contradiction_2.intensified_description
        user_prompt = (
            f"Problem: {problem_model.reformulated_problem}\n\n"
            f"Ideal Final Result: {problem_model.ideal_final_result}\n\n"
            f"Technical Contradiction 1: {tc1_desc}\n"
            f"Technical Contradiction 2: {tc2_desc}\n\n"
            f"Candidates:\n\n" + "\n---\n".join(candidate_summaries)
        )

        def verify() -> SolutionVerification:
            return self._complete(
                solution_verification_prompt(),
                user_prompt,
                SolutionVerification,
                model=model,
                # Pass 3 emits supported_by_methods + source_direction_titles per
                # synthesized solution while judging every candidate from every
                # method, making it the largest generation in the system. Measured at
                # 8.5k-10.5k completion tokens on a simple problem, so the previous
                # hard-coded 6144 truncated it.
                max_tokens=self.deep_max_output_tokens,
                reasoning_effort=reasoning_effort,
                # Pass 3 verifies every candidate from every method in a single call;
                # measured at 52s and 115s on a simple problem with the free model.
                timeout=self.deep_request_timeout,
            )

        result = verify()
        # No solutions at all is a valid answer: every candidate may have failed.
        if result.synthesized_solutions:
            result.synthesized_solutions = _with_text(result.synthesized_solutions)
            if not result.synthesized_solutions:
                result = verify()
                result.synthesized_solutions = _with_text(result.synthesized_solutions)
                if not result.synthesized_solutions:
                    logger.warning("The model returned no usable combined solutions")

        # Clamp LLM-returned concordance fields to the known input set. The
        # prompt instructs exact, character-for-character matches, but LLM
        # paraphrasing is a known failure mode — without this filter the CLI
        # would print fabricated "Merged from:" provenance. Same guardrail
        # pattern as `validated_obs_ids` in evolution/self_evolve.py.
        input_titles = {
            d.get("title", "") for c in candidates for d in c.get("solution_directions", [])
        }
        input_methods = {c["method"] for c in candidates}
        for sol in result.synthesized_solutions:
            sol.source_direction_titles = [
                t for t in sol.source_direction_titles if t in input_titles
            ]
            sol.supported_by_methods = [m for m in sol.supported_by_methods if m in input_methods]
        return result

    def get_embedding(self, text: str) -> list[float]:
        """Get embedding vector for text."""
        self._require_api_base(for_embeddings=True)
        try:
            if HAS_LITELLM:
                response = cast(
                    "EmbeddingResponse",
                    litellm.embedding(
                        model=self.embedding_model,
                        input=[text],
                        dimensions=self.embedding_dimensions,
                        **self._litellm_embedding_kwargs(),
                    ),
                )
                return response.data[0]["embedding"]
            else:
                client = self._get_openai_embedding_client()
                response = client.embeddings.create(
                    model=self.embedding_model,
                    input=[text],
                    dimensions=self.embedding_dimensions,
                )
                return response.data[0].embedding
        except Exception as e:
            raise TrizAIError(
                f"Embedding model '{self.embedding_model}' failed "
                f"(set by embeddings.model in config). {_friendly_error(e)}"
            ) from e

    def cluster_patents(self, patent_abstracts: list[str]) -> list[list[int]]:
        """Use LLM to semantically cluster patent abstracts.

        Returns list of clusters, each cluster is a list of indices into patent_abstracts.
        """

        class ClusterResult(BaseModel):
            clusters: list[list[int]]
            cluster_descriptions: list[str]

        abstracts_text = "\n".join(
            f"[{i}] {_one_line(abstract, _MAX_CLUSTER_CHARS)}"
            for i, abstract in enumerate(patent_abstracts)
        )

        result = self._complete(cluster_patents_prompt(), abstracts_text, ClusterResult)
        # The model may repeat an index or invent one, which would inflate a cluster.
        valid = range(len(patent_abstracts))
        return [[i for i in dict.fromkeys(c) if i in valid] for c in result.clusters]
