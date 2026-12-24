"""The matrix of parameters 1-39 must be the published one.

Up to 0.22.2, only 249 of its 1,248 filled cells were right, and the 234 blank cells were filled.
The cells were taken from two independent published copies, which agree on all but one cell.
"""

import hashlib
import json
from io import StringIO
from unittest.mock import MagicMock

import pytest
from rich.console import Console
from typer.testing import CliRunner

from triz_ai import cli
from triz_ai.engine.analyzer import AnalysisResult, analyze_contradiction
from triz_ai.engine.physical import analyze_physical
from triz_ai.evolution.self_evolve import SearchObservation, consolidate
from triz_ai.knowledge import contradictions, matrix_builder
from triz_ai.knowledge.contradictions import (
    common_principles,
    load_matrix,
    lookup,
    lookup_with_observations,
)
from triz_ai.llm.client import (
    ExtractedContradiction,
    ObservationValidation,
    ObservationValidationBatch,
    SolutionDirection,
    SolutionDirectionBatch,
    TrizAIError,
    ValidatedPrinciple,
)
from triz_ai.patents.store import PatentStore

CLASSIC, BLANK, MODERN = (27, 36), (1, 2), (45, 2)


def _classic_cells():
    return {k: v for k, v in load_matrix().items() if max(k) <= 39 and v}


@pytest.mark.parametrize(
    ("improving", "worsening", "principles"),
    [
        (1, 3, [15, 8, 29, 34]),
        (13, 29, [18]),
        (19, 9, [8, 15, 35]),
        (21, 19, [16, 6, 19, 37]),
        (25, 7, [2, 5, 34, 10]),
        (27, 36, [13, 35, 1]),
        (28, 31, [3, 33, 39, 10]),
    ],
)
def test_published_cells(improving, worsening, principles):
    assert lookup(improving, worsening) == principles


def test_the_whole_classic_matrix_is_the_published_one():
    cells = _classic_cells()
    assert len(cells) == 1248
    rows = [[*pair, sorted(ids)] for pair, ids in sorted(cells.items())]
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16] == "a4e25f84cadf559d"


def _analyze(pair):
    llm = MagicMock()
    llm.extract_contradiction.return_value = ExtractedContradiction(
        improving_param=pair[0], worsening_param=pair[1], reasoning="r", confidence=0.9
    )
    llm.generate_solution_directions.return_value = SolutionDirectionBatch(
        directions=[SolutionDirection(title="T", description="D", principles_applied=[])]
    )
    return analyze_contradiction("problem", None, llm)


def _shown(result, render):
    out = StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "console", Console(file=out, width=250))
        render(result)
    return out.getvalue()


def test_a_blank_classic_cell_uses_general_principles():
    result = _analyze(BLANK)
    assert lookup(*BLANK) == []
    assert result.details["common_principles"] == common_principles(*BLANK)


@pytest.mark.parametrize(
    ("pair", "ai_written"), [(CLASSIC, False), (BLANK, False), (MODERN, True)]
)
def test_the_output_says_which_entries_an_ai_model_wrote(pair, ai_written):
    result = _analyze(pair)
    assert result.details["ai_written_entry"] is ai_written
    assert ("written by an AI model" in _shown(result, cli._render_method_details)) is ai_written


@pytest.mark.parametrize("force", [False, True])
def test_seeding_never_touches_classic_cells(monkeypatch, tmp_path, force):
    """A blank classic cell means that no principle stood out, so it is not missing."""
    cells = {f"{a},{b}": ids for (a, b), ids in load_matrix().items()}
    del cells["45,2"]
    (tmp_path / "matrix.json").write_text(json.dumps(cells))
    matrix = {tuple(map(int, k.split(","))): v for k, v in cells.items()}
    monkeypatch.setattr(matrix_builder, "_DATA_DIR", tmp_path)
    monkeypatch.setattr(matrix_builder, "load_matrix", MagicMock(return_value=matrix))
    llm = MagicMock()
    llm.seed_matrix_row.return_value.entries = []
    matrix_builder.seed_matrix(llm, force=force)
    asked = {(c.args[0], w) for c in llm.seed_matrix_row.call_args_list for w in c.args[1]}
    assert (45, 2) in asked
    assert all(max(pair) >= 40 for pair in asked)


def test_stats_separate_classic_and_ai_written_cells():
    out = CliRunner().invoke(cli.app, ["matrix", "stats"]).output
    assert "1248 of 1482" in out
    assert "863 of 968" in out


# --- Failed suggestions ---


def test_a_failed_suggestion_step_is_shown():
    """The rest of the analysis is kept, but the user must learn why it has no suggestions."""
    llm = MagicMock()
    llm.extract_physical_contradiction.return_value = MagicMock(
        property="p", requirement_a="a", requirement_b="b", separation_principles=[]
    )
    llm.generate_solution_directions.side_effect = TrizAIError("no usable suggestions twice")
    result = analyze_physical("problem", None, llm)
    assert result.solution_directions == []
    assert result.suggestions_error == "no usable suggestions twice"
    assert "no usable suggestions twice" in _shown(result, cli._render_solution_directions)


def test_no_error_is_shown_without_a_failure():
    result = _analyze(CLASSIC)
    assert result.suggestions_error is None
    empty = AnalysisResult(problem="p")
    assert "failed" not in _shown(empty, cli._render_solution_directions)


# --- Traces of the wrong matrix ---


@pytest.fixture
def store(tmp_path):
    store = PatentStore(db_path=tmp_path / "p.db", dimensions=2)
    store.init_db()
    yield store
    store.close()


def test_general_principles_of_blank_classic_cells_ignore_ai_written_cells(monkeypatch):
    before = {(a, b): common_principles(a, b) for a, b in ((1, 2), (2, 9), (39, 27), (17, 5))}
    classic = {pair: ids for pair, ids in load_matrix().items() if max(pair) <= 39}
    monkeypatch.setattr(contradictions, "load_matrix", lambda: classic)
    assert {pair: common_principles(*pair) for pair in before} == before


@pytest.mark.parametrize(("pair", "counts"), [((1, 14), False), ((45, 14), True)])
def test_web_evidence_from_the_wrong_matrix_is_ignored(store, pair, counts):
    """Up to 0.22.2, web pages could only support principles of the wrong matrix."""
    for page in ("web:1", "web:2", "web:3"):
        store.insert_matrix_observation(*pair, 7, page, 0.5)
    assert (pair in store.get_matrix_observations()) is counts
    if not counts:
        assert lookup_with_observations(*pair, store=store) == lookup(*pair) == [28, 27, 18, 40]


def test_saved_pages_are_checked_against_the_published_principles(store):
    """Pages saved before the correction carry the principles of the wrong matrix."""
    for name in "abc":
        store.insert_search_observation(
            SearchObservation(
                id=f"ws:{name}",
                title=name,
                url=f"https://example.com/{name}",
                improving_param=1,
                worsening_param=14,
                principle_ids=[1, 8, 10, 29],
            )
        )
    llm = MagicMock()
    llm.cluster_patents.return_value = []
    llm.validate_observations.return_value = ObservationValidationBatch(
        validations=[
            ObservationValidation(
                observation_id=f"ws:{name}",
                validated_principles=[
                    ValidatedPrinciple(principle_id=p, confidence=0.9) for p in (8, 27)
                ],
            )
            for name in "abc"
        ]
    )
    consolidate(llm, store)
    assert llm.validate_observations.call_args.kwargs["principle_ids"] == [18, 27, 28, 40]
    assert [p for p, *_ in store.get_matrix_observations()[1, 14]] == [27]
