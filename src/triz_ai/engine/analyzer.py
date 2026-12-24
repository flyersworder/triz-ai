"""TRIZ problem analysis pipeline."""

import logging
from typing import Any

from pydantic import BaseModel

from triz_ai.config import load_config
from triz_ai.knowledge.contradictions import (
    common_principles,
    is_ai_written,
    lookup,
    lookup_with_observations,
)
from triz_ai.knowledge.parameters import load_parameters
from triz_ai.knowledge.principles import load_principles
from triz_ai.llm.client import LLMClient
from triz_ai.patents.repository import PatentRepository
from triz_ai.patents.store import PatentStore
from triz_ai.tools import as_text, search_query

logger = logging.getLogger(__name__)

_MAX_PATENTS = 5
_HYBRID_POOL = 20


class AnalysisResult(BaseModel):
    """Result of TRIZ analysis of a problem.

    The result is tool-agnostic at the top level, with tool-specific data in `details`.
    For backward compatibility, contradiction-specific fields are kept but optional.
    `enrichment` holds data from enrichment-stage research tools (empty if none).
    """

    problem: str
    method: str = "technical_contradiction"
    method_confidence: float = 1.0
    secondary_method: str | None = None
    ideal_final_result: str | None = None

    # Contradiction-specific (kept for backward compat, populated from details)
    improving_param: dict | None = None  # {"id": int, "name": str}
    worsening_param: dict | None = None  # {"id": int, "name": str}
    reasoning: str = ""
    contradiction_confidence: float = 1.0
    recommended_principles: list[dict] = []  # [{"id": int, "name": str, "description": str}]

    # Common across all methods
    patent_examples: list[dict] = []
    solution_directions: list[dict] = []  # route() adds "kind": "inventive" or "practical"
    suggestions_error: str | None = None  # Why there are no solution directions from TRIZ
    practical_error: str | None = None  # Why there are no practical ones
    enrichment: list[dict] = []  # Data from enrichment-stage research tools
    details: dict = {}  # Tool-specific data


def analyze_contradiction(
    problem_text: str,
    ideal_final_result: str | None,
    llm_client: LLMClient,
    store: PatentRepository | None = None,
    research_tools: list | None = None,
    check: bool = True,
) -> AnalysisResult:
    """Technical contradiction analysis pipeline.

    Pipeline:
    1. LLM extracts the technical contradiction
    2. Maps to engineering parameters
    3. Looks up contradiction matrix for recommended principles
    4. Searches patent store for examples (search-stage research tools run here)
    5. Generates solution directions
    6. Checks them: repairs or replaces ideas that would not work (unless `check` is off)
    7. Runs enrichment-stage research tools
    """
    # Step 1: Extract contradiction
    contradiction = llm_client.extract_contradiction(problem_text)

    # Step 2: Map to parameters
    parameters = {p.id: p for p in load_parameters()}
    improving = parameters.get(contradiction.improving_param)
    worsening = parameters.get(contradiction.worsening_param)

    if not improving or not worsening:
        raise ValueError(
            f"Invalid parameters: improving={contradiction.improving_param}, "
            f"worsening={contradiction.worsening_param}"
        )

    # Step 3: Lookup matrix (merges static + patent observations when store available)
    principle_ids = lookup_with_observations(
        contradiction.improving_param, contradiction.worsening_param, store=store
    )
    # An empty cell: fill up with general principles, after any observed ones
    filled_up: list[int] = []
    if not lookup(contradiction.improving_param, contradiction.worsening_param):
        general = common_principles(contradiction.improving_param, contradiction.worsening_param)
        filled_up = [p for p in general if p not in principle_ids][: 4 - len(principle_ids)]
        principle_ids = principle_ids + filled_up

    # Map to principle details
    all_principles = {p.id: p for p in load_principles()}
    recommended_principles: list[dict[str, Any]] = []
    for pid in principle_ids:
        p = all_principles.get(pid)
        if p:
            recommended_principles.append(
                {"id": p.id, "name": p.name, "description": p.description}
            )

    # Step 4: Hybrid patent search (if store available)
    patent_examples = search_patents(
        problem_text,
        llm_client,
        store,
        principle_ids=[p["id"] for p in recommended_principles],
        improving_param=contradiction.improving_param,
        worsening_param=contradiction.worsening_param,
        research_tools=research_tools,
    )

    # Step 5: Generate solution directions
    solution_directions = []
    suggestions_error = None
    ideas_checked = None
    if recommended_principles:
        try:
            directions = llm_client.generate_solution_directions(
                problem_text,
                improving_param=improving.name,
                worsening_param=worsening.name,
                principles=recommended_principles,
                patent_examples=patent_examples,
            )
            solution_directions = [d.model_dump() for d in directions.directions]
        except Exception as error:
            suggestions_error = str(error)
            logger.warning(
                "Solution direction generation failed, continuing without", exc_info=True
            )

    # Step 6: The principles lead to unusual ideas, which often would not work as they are
    if check and solution_directions:
        ideas_checked = False
        try:
            checked = llm_client.check_ideas(problem_text, directions.directions)
            if checked.directions:
                solution_directions = [d.model_dump() for d in checked.directions]
                ideas_checked = True
        except Exception as error:
            logger.warning("The ideas could not be checked, keeping them as they are: %s", error)

    improving_dict = {"id": improving.id, "name": improving.name}
    worsening_dict = {"id": worsening.id, "name": worsening.name}

    # Run enrichment tools
    enrichment = run_enrichment_tools(problem_text, solution_directions, research_tools)

    return AnalysisResult(
        problem=problem_text,
        method="technical_contradiction",
        ideal_final_result=ideal_final_result,
        improving_param=improving_dict,
        worsening_param=worsening_dict,
        reasoning=contradiction.reasoning,
        contradiction_confidence=contradiction.confidence,
        recommended_principles=recommended_principles,
        patent_examples=patent_examples,
        solution_directions=solution_directions,
        suggestions_error=suggestions_error,
        enrichment=enrichment,
        details={
            "improving_param": improving_dict,
            "worsening_param": worsening_dict,
            "reasoning": contradiction.reasoning,
            "contradiction_confidence": contradiction.confidence,
            "recommended_principles": recommended_principles,
            "common_principles": filled_up,
            "ideas_checked": ideas_checked,
            "ai_written_entry": is_ai_written(
                contradiction.improving_param, contradiction.worsening_param
            ),
        },
    )


def _relevance_cutoff(store: PatentRepository) -> float | None:
    """Return the largest distance at which a patent counts as relevant, if known."""
    configured = load_config().embeddings.max_distance
    if configured is not None:
        return configured
    return store.default_max_distance if isinstance(store, PatentStore) else None


def search_patents(
    problem_text: str,
    llm_client: LLMClient,
    store: PatentRepository | None,
    principle_ids: list[int] | None = None,
    improving_param: int | None = None,
    worsening_param: int | None = None,
    research_tools: list | None = None,
) -> list[dict]:
    """Search patent store and search-stage research tools for relevant examples.

    Research tools are filtered to those with "search" in their stages.
    Each tool receives a context dict with principle_ids, improving_param,
    and worsening_param when available. Results are deduplicated by title.
    """
    patent_examples: list[dict] = []
    query = search_query(problem_text)

    # 1. Local DB search (existing logic)
    if store is not None:
        try:
            query_embedding = llm_client.get_embedding(query)
            cutoff = _relevance_cutoff(store)
            if principle_ids and improving_param and worsening_param:
                results = store.search_patents_hybrid(
                    query_embedding,
                    principle_ids=principle_ids,
                    improving_param=improving_param,
                    worsening_param=worsening_param,
                    limit=_MAX_PATENTS if cutoff is None else _HYBRID_POOL,
                )
                if cutoff is not None:
                    # Matching principles can rank far patents above close ones, even
                    # enough of them to fill the results. So keep the close patents in
                    # hybrid order, then add any that the ranking left out.
                    nearest = store.search_patents(query_embedding, limit=_HYBRID_POOL)
                    close = [r for r in nearest if r[1] <= cutoff]
                    close_ids = {patent.id for patent, _ in close}
                    ranked = [r for r in results if r[0].id in close_ids]
                    ranked_ids = {patent.id for patent, _ in ranked}
                    left_out = [r for r in close if r[0].id not in ranked_ids]
                    results = (ranked + left_out)[:_MAX_PATENTS]
            else:
                results = store.search_patents(query_embedding, limit=_MAX_PATENTS)
                if cutoff is not None:
                    results = [r for r in results if r[1] <= cutoff]
            if not results:
                logger.info("No stored patent is close enough to this problem")

            all_principles_map = {p.id: p for p in load_principles()}
            for patent, _score in results:
                matched_principles = []
                if principle_ids:
                    classification = store.get_classification(patent.id)
                    if classification:
                        overlap = set(principle_ids) & set(classification.principle_ids)
                        matched_principles = [
                            all_principles_map[pid].name
                            for pid in overlap
                            if pid in all_principles_map
                        ]
                patent_examples.append(
                    {
                        "id": patent.id,
                        "title": patent.title,
                        "abstract": patent.abstract or "",
                        "assignee": patent.assignee,
                        "filing_date": patent.filing_date,
                        "matched_principles": matched_principles,
                    }
                )
        except Exception as e:
            logger.warning("Patent search failed, continuing without patent examples: %s", e)
            logger.debug("Patent search traceback", exc_info=True)

    # 2. Research tools (search stage)
    if research_tools:
        seen_titles = {p["title"].lower() for p in patent_examples}
        search_context: dict = {"stage": "search"}
        if principle_ids:
            search_context["principle_ids"] = principle_ids
        if improving_param:
            search_context["improving_param"] = improving_param
        if worsening_param:
            search_context["worsening_param"] = worsening_param

        for tool in research_tools:
            if "search" not in tool.stages:
                continue
            try:
                tool_results = tool.fn(query, search_context)
                for item in tool_results:
                    title = as_text(item.get("title"))
                    if not title or title.lower() in seen_titles:
                        continue
                    seen_titles.add(title.lower())
                    # Tools shared with other stages return "content" instead.
                    abstract = as_text(item.get("abstract")) or as_text(item.get("content"))
                    patent_examples.append(
                        {
                            "id": item.get("id", ""),
                            "title": title,
                            "abstract": abstract,
                            "assignee": item.get("assignee"),
                            "filing_date": item.get("filing_date"),
                            "url": item.get("url"),
                            "matched_principles": item.get("matched_principles", []),
                            "source": tool.name,
                        }
                    )
            except Exception:
                logger.warning("Research tool '%s' failed, skipping", tool.name, exc_info=True)

    return patent_examples


def run_enrichment_tools(
    problem_text: str,
    solution_directions: list[dict],
    research_tools: list | None = None,
) -> list[dict]:
    """Run enrichment-stage research tools after solution generation."""
    if not research_tools:
        return []
    from triz_ai.tools import run_stage_tools

    return run_stage_tools(
        research_tools,
        "enrichment",
        search_query(problem_text),
        extra_context={"solution_directions": solution_directions},
    )


def analyze(
    problem_text: str,
    llm_client: LLMClient | None = None,
    store: PatentRepository | None = None,
) -> AnalysisResult:
    """Analyze a technical problem using TRIZ methodology.

    Legacy entry point — delegates to analyze_contradiction for backward compatibility.
    """
    if llm_client is None:
        llm_client = LLMClient()

    return analyze_contradiction(problem_text, None, llm_client, store)
