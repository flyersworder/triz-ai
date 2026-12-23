"""Contradictions that the matrix has no principles for.

The 105 empty cells all involve a modern parameter (40-50). They used to end the
analysis without any solution directions.
"""

from io import StringIO
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from triz_ai import cli
from triz_ai.engine.analyzer import analyze_contradiction
from triz_ai.knowledge import contradictions
from triz_ai.knowledge.contradictions import common_principles, lookup
from triz_ai.llm.client import ExtractedContradiction, SolutionDirection, SolutionDirectionBatch

EMPTY = (45, 40)
FILLED = (9, 1)


def test_every_contradiction_has_common_principles():
    for improving in range(1, 51):
        for worsening in range(1, 51):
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


def _analyze(pair):
    llm = MagicMock()
    llm.extract_contradiction.return_value = ExtractedContradiction(
        improving_param=pair[0], worsening_param=pair[1], reasoning="r", confidence=0.9
    )
    llm.generate_solution_directions.return_value = SolutionDirectionBatch(
        directions=[SolutionDirection(title="T", description="D", principles_applied=[])]
    )
    return analyze_contradiction("problem", None, llm)


def test_an_empty_cell_still_gives_solution_directions():
    assert lookup(*EMPTY) == []
    result = _analyze(EMPTY)
    assert [p["id"] for p in result.recommended_principles] == common_principles(*EMPTY)
    assert result.solution_directions
    assert result.details["principles_source"] == "common"


def test_a_filled_cell_is_used_as_before():
    result = _analyze(FILLED)
    assert [p["id"] for p in result.recommended_principles] == lookup(*FILLED)
    assert result.details["principles_source"] == "matrix"


@pytest.mark.parametrize(("pair", "shown"), [(EMPTY, True), (FILLED, False)])
def test_the_output_says_when_principles_are_general(monkeypatch, pair, shown):
    out = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=200))
    cli._render_method_details(_analyze(pair))
    assert ("no entry for this contradiction" in out.getvalue()) is shown
