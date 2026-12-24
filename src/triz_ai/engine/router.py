"""Problem classifier + IFR + RCA + dispatch to appropriate TRIZ pipeline."""

import copy
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from triz_ai.engine.analyzer import AnalysisResult, analyze_contradiction, run_enrichment_tools
from triz_ai.engine.function_analysis import analyze_functions
from triz_ai.engine.physical import analyze_physical
from triz_ai.engine.su_field import analyze_su_field
from triz_ai.engine.trends import analyze_trends
from triz_ai.engine.trimming import analyze_trimming
from triz_ai.llm.client import LLMClient, SolutionDirection
from triz_ai.patents.repository import PatentRepository

logger = logging.getLogger(__name__)

VALID_METHODS = {
    "technical_contradiction",
    "physical_contradiction",
    "su_field",
    "function_analysis",
    "trimming",
    "trends",
}

IDEA_KINDS = ("practical", "inventive", "both")
PLAIN_PROMPT = "plain_prompt"  # the method of a result without a TRIZ analysis

# CLI-friendly aliases (allow hyphens)
_METHOD_ALIASES = {
    "technical-contradiction": "technical_contradiction",
    "physical-contradiction": "physical_contradiction",
    "su-field": "su_field",
    "function-analysis": "function_analysis",
}


def _get_pipeline(method: str):
    """Get pipeline function by method name (lazy lookup for testability)."""
    pipelines = {
        "technical_contradiction": analyze_contradiction,
        "physical_contradiction": analyze_physical,
        "su_field": analyze_su_field,
        "function_analysis": analyze_functions,
        "trimming": analyze_trimming,
        "trends": analyze_trends,
    }
    return pipelines[method]


def _normalize_method(method: str) -> str:
    """Normalize method name, supporting both underscore and hyphen forms."""
    method = method.strip().lower()
    return _METHOD_ALIASES.get(method, method)


def _check_options(ideas: str, method: str | None) -> tuple[str, str | None]:
    """Normalize the options, or raise ValueError before any call is made."""
    ideas = ideas.strip().lower()
    if ideas not in IDEA_KINDS:
        raise ValueError(f"Unknown ideas '{ideas}'. Valid values: {', '.join(IDEA_KINDS)}")
    if not method:
        return ideas, None
    if ideas == "practical":
        raise ValueError("Practical ideas come without TRIZ, so they cannot have a method.")
    normalized = _normalize_method(method)
    if normalized not in VALID_METHODS:
        raise ValueError(
            f"Unknown method '{method}'. Valid methods: {', '.join(sorted(VALID_METHODS))}"
        )
    return ideas, normalized


def _in_background(fn: Callable[..., Any], *args: Any) -> Future:
    """Run a call in a daemon thread.

    An executor would wait for its thread at the end, so Ctrl-C would hang until a slow
    model has answered.
    """
    future: Future = Future()

    def run() -> None:
        try:
            future.set_result(fn(*args))
        except Exception as error:
            future.set_exception(error)

    threading.Thread(target=run, daemon=True, name="practical-ideas").start()
    return future


def _without_stage(tools: list | None, stage: str) -> list | None:
    """Copies of the tools that skip a stage."""
    if not tools:
        return tools
    copies = [copy.copy(tool) for tool in tools]
    for tool in copies:
        tool.stages = [s for s in tool.stages if s != stage]
    return copies


def route(
    problem_text: str,
    llm_client: LLMClient,
    store: PatentRepository | None = None,
    method: str | None = None,
    router_model: str | None = None,
    research_tools: list | None = None,
    ideas: str = "both",
) -> AnalysisResult:
    """Suggest solutions for a problem.

    `ideas` decides which kinds, and each solution direction has its "kind":
    - "inventive": unusual ideas from the TRIZ pipeline that fits the problem. A second step
      repairs or replaces ideas that would not work or that repeat a practical one.
    - "practical": what an experienced engineer would suggest, from a plain prompt without
      TRIZ. The result has the method "plain_prompt" and no analysis.
    - "both": the two at the same time, inventive ones first. If one of them fails, the
      result has the other and says why (`suggestions_error`, `practical_error`). If the
      analysis worked but no ideas could be written, the result has only the analysis.

    Text from context-stage research tools reaches both kinds. Search results reach only
    the inventive ones. Enrichment-stage tools run once, for all ideas.
    """
    ideas, method = _check_options(ideas, method)

    # Run context tools (enriches problem text for all downstream calls)
    if research_tools:
        from triz_ai.tools import add_context, run_stage_tools

        context_results = run_stage_tools(research_tools, "context", problem_text)
        problem_text = add_context(problem_text, context_results)

    if ideas == "practical":
        batch = llm_client.practical_directions(problem_text)
        result = AnalysisResult(problem=problem_text, method=PLAIN_PROMPT)
    else:
        # Inventive ideas need them too, because the check compares the two kinds
        practical = _in_background(llm_client.practical_directions, problem_text)
        triz_error: Exception | None = None
        try:
            # Enrichment has to wait for the final ideas
            result = _run_triz(
                problem_text,
                llm_client,
                store,
                method,
                router_model,
                _without_stage(research_tools, "enrichment"),
            )
        except Exception as error:
            if ideas == "inventive":
                raise
            logger.warning("The TRIZ analysis failed: %s", error)
            triz_error = error
            result = AnalysisResult(
                problem=problem_text, method=PLAIN_PROMPT, suggestions_error=str(error)
            )
        batch = None
        try:
            batch = practical.result()
        except Exception as error:
            if triz_error:
                raise triz_error from None
            logger.warning("Practical ideas could not be written: %s", error)
            if ideas == "both":
                result.practical_error = str(error)
        _check_ideas(result, llm_client, batch.directions if batch else [])
        if ideas == "inventive":
            batch = None

    for direction in result.solution_directions:
        direction["kind"] = "inventive"
    if batch:
        result.solution_directions += [
            d.model_dump() | {"kind": "practical"} for d in batch.directions
        ]
    # The analysis may have rewritten the problem, and the ideas are for the new text
    if result.problem != problem_text:
        problem_text = result.problem
    result.enrichment = run_enrichment_tools(
        problem_text, result.solution_directions, research_tools
    )
    return result


def _check_ideas(
    result: AnalysisResult, llm_client: LLMClient, avoid: list[SolutionDirection]
) -> None:
    """Make the ideas of a TRIZ pipeline workable, and different from the practical ones.

    TRIZ leads to unusual ideas, but many would not work as they are, and some are what an
    engineer would suggest anyway. If the check fails, the ideas stay as they are.
    """
    if not result.solution_directions:
        return
    result.details["ideas_checked"] = False
    result.details["ideas_compared"] = False
    try:
        ideas = [SolutionDirection.model_validate(d) for d in result.solution_directions]
        checked = llm_client.check_ideas(result.problem, ideas, avoid=avoid).directions
        if checked:
            result.solution_directions = [d.model_dump() for d in checked]
            result.details["ideas_checked"] = True
            result.details["ideas_compared"] = bool(avoid)
    except Exception as error:
        logger.warning("The ideas could not be checked, keeping them as they are: %s", error)


def _run_triz(
    problem_text: str,
    llm_client: LLMClient,
    store: PatentRepository | None,
    method: str | None,
    router_model: str | None,
    research_tools: list | None,
) -> AnalysisResult:
    """Route a problem to the appropriate TRIZ analysis pipeline.

    1. Formulate IFR (always)
    2. If a method is specified, skip classification
    3. Otherwise classify → get primary/secondary method
    4. If confidence < 0.4, run RCA to reformulate, then re-classify
    5. Dispatch to appropriate pipeline
    6. Attach secondary method suggestion
    """
    # Step 1: Formulate IFR (always, using enriched problem text)
    ideal_final_result = None
    try:
        ifr = llm_client.formulate_ifr(problem_text)
        ideal_final_result = ifr.ideal_result
    except Exception:
        logger.warning("IFR formulation failed, continuing without", exc_info=True)

    # Step 2: Determine method
    primary_method: str
    secondary_method: str | None = None
    method_confidence: float = 1.0

    if method:
        primary_method = method
    else:
        # Step 3: Classify
        classification = llm_client.classify_problem(problem_text, model=router_model)
        primary_method = classification.primary_method
        secondary_method = classification.secondary_method
        method_confidence = classification.confidence

        # Step 4: Low confidence → RCA → re-classify
        if method_confidence < 0.4:
            try:
                rca = llm_client.analyze_root_cause(problem_text)
                problem_text = rca.reformulated_problem
                classification = llm_client.classify_problem(problem_text, model=router_model)
                primary_method = classification.primary_method
                secondary_method = classification.secondary_method
                method_confidence = classification.confidence
            except Exception:
                logger.warning(
                    "Root cause analysis failed, using original classification", exc_info=True
                )

        # Normalize and validate
        primary_method = _normalize_method(primary_method)
        if primary_method not in VALID_METHODS:
            logger.warning("Classifier returned unknown method '%s', defaulting", primary_method)
            primary_method = "technical_contradiction"

    # Step 5: Dispatch
    pipeline = _get_pipeline(primary_method)
    result = pipeline(
        problem_text, ideal_final_result, llm_client, store, research_tools=research_tools
    )

    # Self-evolution: collect web search observations
    if store is not None and research_tools:
        try:
            from triz_ai.evolution.self_evolve import (
                collect_search_observations,
                maybe_auto_consolidate,
            )

            collected = collect_search_observations(result, store)
            if collected > 0:
                store.increment_analysis_count()
            maybe_auto_consolidate(llm_client, store)
        except Exception:
            logger.warning("Self-evolution collection failed, continuing", exc_info=True)

    # Step 6: Attach metadata
    result.method_confidence = method_confidence
    if secondary_method:
        normalized_secondary = _normalize_method(secondary_method)
        if normalized_secondary in VALID_METHODS:
            result.secondary_method = normalized_secondary

    return result
