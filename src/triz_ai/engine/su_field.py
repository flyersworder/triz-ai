"""Su-Field analysis pipeline."""

import logging
import re

from triz_ai.engine.analyzer import AnalysisResult, run_enrichment_tools, search_patents
from triz_ai.knowledge.solutions import load_standard_solutions
from triz_ai.llm.client import LLMClient, StandardSolution
from triz_ai.patents.repository import PatentRepository

logger = logging.getLogger(__name__)


def _from_our_list(recommended: list[StandardSolution]) -> list[tuple[StandardSolution, str]]:
    """The recommended standards with the name and description from our list.

    The model writes number and name itself, so they may not belong together. An exact name wins,
    because the reason that the model gives was written for it. Otherwise the number counts.
    """
    known = {s.id: s for s in load_standard_solutions()}
    by_name = {s.name.lower(): s for s in known.values()}
    found = {}
    for solution in recommended:
        number = re.search(r"\d\.\d\.\d+", solution.id)
        numbered = known.get(number.group()) if number else None
        standard = by_name.get(solution.name.strip(" .").lower(), numbered)
        if standard is None:
            logger.warning("Dropped the unknown standard solution %r", solution.id)
            continue
        if standard is not numbered:
            logger.warning("Standard solution %r is %s by name", solution.id, standard.id)
        if standard.id not in found:
            named = solution.model_copy(update={"id": standard.id, "name": standard.name})
            found[standard.id] = (named, standard.description)
    return list(found.values())


def analyze_su_field(
    problem_text: str,
    ideal_final_result: str | None,
    llm_client: LLMClient,
    store: PatentRepository | None = None,
    research_tools: list | None = None,
) -> AnalysisResult:
    """Su-Field analysis pipeline.

    1. Identify substances and field in the system
    2. Classify the problem type (incomplete/harmful/inefficient)
    3. Recommend standard solutions
    4. Search patents for examples
    5. Generate solution directions
    6. Run enrichment-stage research tools
    """
    result = llm_client.analyze_su_field(problem_text)
    standards = _from_our_list(result.standard_solutions)

    patent_examples = search_patents(
        problem_text, llm_client, store, research_tools=research_tools
    )

    # Generate solution directions from standard solutions
    solution_directions = []
    suggestions_error = None
    try:
        principles = [
            {"name": s.name, "description": f"{description} Why here: {s.applicability}"}
            for s, description in standards
        ]
        if principles:
            directions = llm_client.generate_solution_directions(
                problem_text,
                improving_param=f"Su-Field interaction ({result.field})",
                worsening_param=f"Problem: {result.problem_type}",
                principles=principles,
                patent_examples=patent_examples,
            )
            solution_directions = [d.model_dump() for d in directions.directions]
        else:
            suggestions_error = "The model found no standard solution for this problem."
    except Exception as error:
        suggestions_error = str(error)
        logger.warning("Solution direction generation failed, continuing without", exc_info=True)

    enrichment = run_enrichment_tools(problem_text, solution_directions, research_tools)

    return AnalysisResult(
        problem=problem_text,
        method="su_field",
        ideal_final_result=ideal_final_result,
        reasoning=f"Su-Field model: {', '.join(result.substances)} interacting via "
        f"{result.field} — problem type: {result.problem_type}",
        patent_examples=patent_examples,
        solution_directions=solution_directions,
        suggestions_error=suggestions_error,
        enrichment=enrichment,
        details={
            "substances": result.substances,
            "field": result.field,
            "problem_type": result.problem_type,
            "standard_solutions": [s.model_dump() for s, _ in standards],
        },
    )
