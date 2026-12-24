"""Contradictions that the matrix has no principles for.

105 empty cells involve a modern parameter (40-50), and 234 cells of the classic matrix are blank.
They used to end the analysis without any solution directions.
"""

import json
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from rich.console import Console

from triz_ai import cli
from triz_ai.engine.analyzer import analyze_contradiction
from triz_ai.evolution.self_evolve import collect_search_observations
from triz_ai.knowledge import contradictions
from triz_ai.knowledge.contradictions import common_principles, lookup
from triz_ai.llm.client import (
    ExtractedContradiction,
    LLMClient,
    SolutionDirection,
    SolutionDirectionBatch,
)
from triz_ai.tools import ResearchTool

EMPTY = (45, 40)
FILLED = (9, 1)


def test_every_contradiction_has_common_principles():
    for improving in range(1, 51):
        for worsening in range(1, 51):
            if improving != worsening:
                found = common_principles(improving, worsening)
                assert len(found) == len(set(found)) == 4, (improving, worsening)


def test_common_principles_come_from_both_parameters(monkeypatch):
    matrix = {
        (45, 1): [10, 20],
        (45, 2): [10, 30],
        (3, 40): [20, 5],
        (4, 40): [20, 5],
        (6, 7): [39, 39, 39],  # neither parameter
        (40, 8): [38],  # the improving side of 40 is another question
    }
    monkeypatch.setattr(contradictions, "load_matrix", lambda: matrix)
    # 20: once in the row and twice in the column. 5 and 10: twice. 30: once.
    assert common_principles(45, 40) == [20, 5, 10, 30]


def _store(observed=None):
    """A store with matrix observations: {pair: [(principle, count, confidence)]}."""
    store = MagicMock()
    store.get_matrix_observations.return_value = observed or {}
    store.search_patents_hybrid.return_value = []
    return store


def _analyze(pair, store=None, research_tools=None):
    llm = MagicMock()
    llm.extract_contradiction.return_value = ExtractedContradiction(
        improving_param=pair[0], worsening_param=pair[1], reasoning="r", confidence=0.9
    )
    llm.check_ideas.side_effect = lambda _, ideas: SolutionDirectionBatch(directions=ideas)
    llm.generate_solution_directions.return_value = SolutionDirectionBatch(
        directions=[SolutionDirection(title="T", description="D", principles_applied=[])]
    )
    return analyze_contradiction("problem", None, llm, store, research_tools=research_tools)


def _ids(result):
    return [p["id"] for p in result.recommended_principles]


def test_an_empty_cell_still_gives_solution_directions():
    assert lookup(*EMPTY) == []
    result = _analyze(EMPTY)
    assert _ids(result) == result.details["common_principles"] == common_principles(*EMPTY)
    assert result.solution_directions


def test_a_filled_cell_is_used_as_before():
    result = _analyze(FILLED)
    assert _ids(result) == lookup(*FILLED)
    assert result.details["common_principles"] == []


def test_observed_principles_come_first_and_common_ones_fill_up():
    """One observed principle must not replace four suggestions with a single one."""
    common = common_principles(*EMPTY)
    seen = common[2]  # already among the common ones: must not appear twice
    result = _analyze(EMPTY, _store({EMPTY: [(35, 5, 0.9), (seen, 3, 0.9)]}))
    rest = [p for p in common if p != seen][:2]
    assert _ids(result) == [35, seen, *rest]
    assert result.details["common_principles"] == rest


def test_a_filled_cell_is_not_filled_up():
    """Cells with fewer than four principles are the matrix's own answer."""
    short = next(p for p, ids in contradictions.load_matrix().items() if 0 < len(ids) < 4)
    assert _ids(_analyze(short, _store())) == lookup(*short)


@pytest.mark.parametrize(
    ("pair", "observed", "shown"),
    [(EMPTY, [], 4), (EMPTY, [(35, 5, 0.9)], 3), (FILLED, [], 0)],
)
def test_the_output_names_the_general_principles(monkeypatch, pair, observed, shown):
    result = _analyze(pair, _store({pair: observed}))
    out = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=250))
    cli._render_method_details(result)
    notice = [line for line in out.getvalue().splitlines() if "no entry" in line]
    assert len(notice) == bool(shown)
    if shown:
        ids = ", ".join(str(p) for p in _ids(result)[-shown:])
        assert f"({ids})" in notice[0]


@pytest.mark.parametrize(("observed", "stored"), [([], []), ([(35, 5, 0.9)], [35])])
def test_guesses_are_not_stored_as_recommendations(observed, stored):
    """Web pages must not be checked against guesses, or only guesses could be learned."""
    tool = ResearchTool(
        name="web", description="d", fn=lambda q, c: [{"title": "Page", "abstract": "a"}]
    )
    store = _store({EMPTY: observed})
    result = _analyze(EMPTY, store, [tool])
    assert collect_search_observations(result, store) == 1
    assert store.insert_search_observation.call_args.args[0].principle_ids == stored


def test_a_parameter_cannot_contradict_itself():
    with pytest.raises(ValidationError, match="physical contradiction"):
        ExtractedContradiction(improving_param=45, worsening_param=45, reasoning="r")


def test_the_model_gets_a_second_try_after_naming_one_parameter_twice():
    def reply(worsening):
        content = json.dumps(
            {
                "improving_param": 45,
                "worsening_param": worsening,
                "reasoning": "r",
                "confidence": 1,
            }
        )
        choice = MagicMock(finish_reason="stop")
        choice.message.content = content
        return MagicMock(choices=[choice])

    with patch("triz_ai.llm.client.litellm.completion", side_effect=[reply(45), reply(40)]) as m:
        result = LLMClient().extract_contradiction("problem")
    assert (result.improving_param, result.worsening_param) == (45, 40)
    assert m.call_count == 2
