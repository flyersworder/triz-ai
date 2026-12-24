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
from triz_ai.engine import analyzer, ariz
from triz_ai.engine.analyzer import analyze_contradiction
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


def _llm(check):
    llm = MagicMock()
    llm.extract_contradiction.return_value = ExtractedContradiction(
        improving_param=27, worsening_param=36, reasoning="r", confidence=0.9
    )
    llm.generate_solution_directions.return_value = SolutionDirectionBatch(directions=[IDEA])
    if isinstance(check, Exception):
        llm.check_ideas.side_effect = check
    else:
        llm.check_ideas.return_value = SolutionDirectionBatch(directions=check)
    return llm


def _shown(result):
    out = StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "console", Console(file=out, width=250))
        cli._render_solution_directions(result)
    return out.getvalue()


def test_the_checked_ideas_are_the_suggestions():
    llm = _llm([CHECKED])
    result = analyze_contradiction("problem", None, llm)
    llm.check_ideas.assert_called_once_with("problem", [IDEA])
    assert [d["title"] for d in result.solution_directions] == [CHECKED.title]
    assert result.details["ideas_checked"] is True
    assert "not checked" not in _shown(result)


@pytest.mark.parametrize("check", [TrizAIError("no answer"), ProviderUnavailableError("down"), []])
def test_a_failed_check_keeps_the_ideas_and_says_so(check):
    result = analyze_contradiction("problem", None, _llm(check))
    assert [d["title"] for d in result.solution_directions] == [IDEA.title]
    assert result.suggestions_error is None
    assert result.details["ideas_checked"] is False
    assert "not checked" in _shown(result)


def test_deep_mode_leaves_the_check_to_its_own_verification(monkeypatch):
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(analyzer, "analyze_contradiction", fake)
    ariz._get_pipeline_fn("technical_contradiction")("problem", None, MagicMock())
    assert seen["check"] is False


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
