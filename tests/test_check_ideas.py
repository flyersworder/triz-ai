"""The second step of `analyze`: TRIZ gives unusual ideas, the check makes them workable.

In experiments/method-test, checked ideas were more useful than unchecked ones for 30 of 30
problems.
"""

import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from triz_ai import cli
from triz_ai.engine import ariz, router
from triz_ai.engine.analyzer import AnalysisResult
from triz_ai.engine.router import route
from triz_ai.llm.client import (
    ExtractedContradiction,
    LLMClient,
    ProviderUnavailableError,
    SolutionDirection,
    SolutionDirectionBatch,
    TrizAIError,
)

IDEA = SolutionDirection(
    title="Swelling pouch",
    description="A thin pouch swells when it gets hot and blocks the path of the gas.",
    principles_applied=["Flexible shells and thin films"],
)
CHECKED = SolutionDirection(
    title="Swelling pouch with a vent",
    description="The pouch gets a vent, so that the gas leaves the pack before the pouch bursts.",
    principles_applied=["Flexible shells and thin films"],
)


PLAIN = SolutionDirection(
    title="Vent duct", description="A duct takes the gas out of the pack.", principles_applied=[]
)


def _llm(check):
    llm = MagicMock()
    llm.practical_directions.return_value = SolutionDirectionBatch(directions=[PLAIN])
    if isinstance(check, Exception):
        llm.check_ideas.side_effect = check
    else:
        llm.check_ideas.return_value = SolutionDirectionBatch(directions=check)
    return llm


@pytest.fixture(autouse=True)
def pipeline(monkeypatch):
    """A stand-in for all TRIZ pipelines, with one idea."""
    fake = MagicMock(
        side_effect=lambda problem, *_, **__: AnalysisResult(
            problem=problem, solution_directions=[IDEA.model_dump()]
        )
    )
    monkeypatch.setattr(router, "_get_pipeline", lambda method: fake)
    return fake


def _titles(result, kind="inventive"):
    return [d["title"] for d in result.solution_directions if d["kind"] == kind]


def _shown(result):
    out = StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "console", Console(file=out, width=250))
        cli._render_solution_directions(result)
    return out.getvalue()


@pytest.mark.parametrize("method", sorted(router.VALID_METHODS))
def test_the_ideas_of_every_method_are_checked_against_the_practical_ones(method):
    """Without the check, a third of them repeated a practical idea."""
    llm = _llm([CHECKED])
    result = route("problem", llm, method=method)
    llm.check_ideas.assert_called_once_with("problem", [IDEA], avoid=[PLAIN])
    assert _titles(result) == [CHECKED.title]
    assert _titles(result, "practical") == [PLAIN.title]
    assert result.details["ideas_checked"] is True
    assert "not checked" not in _shown(result)


def test_inventive_ideas_alone_also_avoid_the_obvious_ones():
    llm = _llm([CHECKED])
    result = route("problem", llm, method="trimming", ideas="inventive")
    llm.check_ideas.assert_called_once_with("problem", [IDEA], avoid=[PLAIN])
    assert [d["title"] for d in result.solution_directions] == [CHECKED.title]


@pytest.mark.parametrize("ideas", ["both", "inventive"])
def test_the_check_runs_without_practical_ideas(ideas):
    llm = _llm([CHECKED])
    llm.practical_directions.side_effect = ProviderUnavailableError("down")
    result = route("problem", llm, method="trends", ideas=ideas)
    llm.check_ideas.assert_called_once_with("problem", [IDEA], avoid=[])
    assert [d["title"] for d in result.solution_directions] == [CHECKED.title]


def test_no_check_without_inventive_ideas(pipeline):
    pipeline.side_effect = lambda problem, *_, **__: AnalysisResult(problem=problem)
    llm = _llm([CHECKED])
    route("problem", llm, method="trends")
    llm.check_ideas.assert_not_called()


@pytest.mark.parametrize("check", [TrizAIError("no answer"), ProviderUnavailableError("down"), []])
def test_a_failed_check_keeps_the_ideas_and_says_so(check):
    result = route("problem", _llm(check), method="su_field")
    assert _titles(result) == [IDEA.title]
    assert result.suggestions_error is None
    assert result.details["ideas_checked"] is False
    assert "not checked" in _shown(result)


def test_the_pipelines_leave_the_check_to_the_router():
    """Deep mode runs them too, and verifies all ideas in its last pass."""
    llm = MagicMock()
    llm.extract_contradiction.return_value = ExtractedContradiction(
        improving_param=27, worsening_param=36, reasoning="r", confidence=0.9
    )
    llm.generate_solution_directions.return_value = SolutionDirectionBatch(directions=[IDEA])
    result = ariz._get_pipeline_fn("technical_contradiction")("problem", None, llm)
    assert [d["title"] for d in result.solution_directions] == [IDEA.title]
    llm.check_ideas.assert_not_called()


# --- The call to the model ---


@pytest.fixture
def replies(monkeypatch):
    state = SimpleNamespace(queue=[], prompts=[])

    def complete(self, system, user, schema, **kwargs):
        state.prompts.append(system + "\n" + user)
        return schema.model_validate(json.loads(json.dumps(state.queue.pop(0))))

    monkeypatch.setattr(LLMClient, "_complete", complete)
    return state


def test_the_model_sees_the_problem_and_the_ideas(replies):
    replies.queue = [{"directions": [CHECKED.model_dump()]}]
    batch = LLMClient().check_ideas("stop the gas", [IDEA])
    assert batch.directions == [CHECKED]
    assert "stop the gas" in replies.prompts[0]
    assert IDEA.title in replies.prompts[0]
    assert IDEA.description in replies.prompts[0]


def test_invented_principles_are_left_out(replies):
    """The model may only name principles that the ideas used."""
    reply = CHECKED.model_dump() | {
        "principles_applied": ["Flexible shells and thin films", "Swelling", "Segmentation"]
    }
    replies.queue = [{"directions": [reply]}]
    batch = LLMClient().check_ideas("p", [IDEA])
    assert batch.directions[0].principles_applied == ["Flexible shells and thin films"]


def test_a_principle_with_an_explanation_keeps_its_name(replies):
    """Models like to add how the principle is used."""
    reply = CHECKED.model_dump() | {
        "principles_applied": [
            "flexible shells and thin films (the pouch)",
            "Flexible shells",
        ]
    }
    replies.queue = [{"directions": [reply]}]
    batch = LLMClient().check_ideas("p", [IDEA])
    assert batch.directions[0].principles_applied == ["Flexible shells and thin films"]


@pytest.mark.parametrize(
    ("used", "returned"),
    [
        ("Nested doll/Nesting", "Nested doll"),
        ("Nested doll/Nesting", "nesting"),
        ("Segmentation", "1. Segmentation"),
        ("Segmentation", "Principle 1: Segmentation"),
        ("Segmentation: split the cell", "Segmentation"),
        ("Taking out/Extraction", "Extraction (of the heat)"),
    ],
)
def test_other_spellings_of_a_principle_are_recognized(replies, used, returned):
    idea = IDEA.model_copy(update={"principles_applied": [used, "Dynamics"]})
    replies.queue = [{"directions": [CHECKED.model_dump() | {"principles_applied": [returned]}]}]
    assert LLMClient().check_ideas("p", [idea]).directions[0].principles_applied == [used]


def test_a_check_that_loses_ideas_is_repeated(replies):
    one = {"directions": [CHECKED.model_dump()]}
    replies.queue = [one, {"directions": [CHECKED.model_dump()] * 2}]
    assert len(LLMClient().check_ideas("p", [IDEA, IDEA]).directions) == 2
    replies.queue = [one, one]
    with pytest.raises(TrizAIError):  # analyze then keeps the ideas it had
        LLMClient().check_ideas("p", [IDEA, IDEA])


def test_checked_ideas_without_a_description_are_an_error(replies):
    empty = CHECKED.model_dump() | {"description": "..."}
    replies.queue = [{"directions": [empty]}] * 2
    with pytest.raises(TrizAIError):
        LLMClient().check_ideas("p", [IDEA])


def test_the_prompt_lists_what_to_avoid(replies):
    replies.queue = [{"directions": [CHECKED.model_dump()]}] * 2
    LLMClient().check_ideas("p", [IDEA], avoid=[PLAIN])
    LLMClient().check_ideas("p", [IDEA])
    assert PLAIN.description in replies.prompts[0]
    assert "already suggested" in replies.prompts[0].lower()
    assert "already suggested" not in replies.prompts[1].lower()


@pytest.mark.parametrize(
    ("used", "returned", "expected"),
    [
        (["Time: act before", "Time: alternate"], "Time: alternate", ["Time: alternate"]),
        (["Time: act before", "Time: alternate"], "time: Alternate", ["Time: alternate"]),
        (["Time: act before", "Time: alternate"], "Time", ["Time: act before"]),  # only one
        (["Principle 35", "Principle 1"], "Principle 35", ["Principle 35"]),
        (["35", "1"], "35", ["35"]),
        (["Principle 35"], "35", ["Principle 35"]),
    ],
)
def test_a_returned_name_stands_for_one_principle(replies, used, returned, expected):
    """Names of different principles can start with the same words."""
    ideas = [IDEA.model_copy(update={"principles_applied": [u]}) for u in used]
    checked = CHECKED.model_dump() | {"principles_applied": [returned]}
    replies.queue = [{"directions": [checked] * len(used)}]
    batch = LLMClient().check_ideas("p", ideas)
    assert batch.directions[0].principles_applied == expected


def test_inventive_ideas_say_when_they_were_not_compared(caplog):
    llm = _llm([CHECKED])
    result = route("problem", llm, method="trends", ideas="inventive")
    assert result.details["ideas_compared"] is True
    assert "not compared" not in _shown(result)
    llm.practical_directions.side_effect = ProviderUnavailableError("down")
    result = route("problem", llm, method="trends", ideas="inventive")
    assert result.details["ideas_compared"] is False
    assert "not compared" in _shown(result)
    assert "down" in caplog.text
