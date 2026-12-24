"""Suggestions without a real description, such as "...", must not reach the user."""

import json
from types import SimpleNamespace

import pytest

from triz_ai.engine.ariz import (
    ResourceInventory,
    StructuredProblemModel,
    TechnicalContradiction,
)
from triz_ai.llm import client as client_module
from triz_ai.llm.client import LLMClient, TrizAIError

REAL = (
    "Split the seal into a rigid outer zone and a flexible inner zone, so that it can be folded."
)


@pytest.fixture
def replies(monkeypatch):
    """Queue raw model replies; `calls` records the requests."""
    queue, calls = [], []

    def completion(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content=json.dumps(queue.pop(0)))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    monkeypatch.setattr(client_module, "HAS_LITELLM", True)
    monkeypatch.setattr(client_module.litellm, "completion", completion)
    return SimpleNamespace(queue=queue, calls=calls)


def _batch(*descriptions):
    return {
        "directions": [
            {"title": f"Title {i}", "description": d, "principles_applied": []}
            for i, d in enumerate(descriptions, 1)
        ]
    }


def _generate():
    result = LLMClient().generate_solution_directions("problem", "Speed", "Weight", [], [])
    return [d.description for d in result.directions]


@pytest.mark.parametrize("empty", ["...", "…", "", "  \n", "TBD", "<description>", "- . -"])
def test_suggestion_without_text_is_dropped(replies, empty):
    replies.queue += [_batch(REAL, empty)]
    assert _generate() == [REAL]
    assert len(replies.calls) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Use SMA to switch stiffness modes.",
        "将密封件分为刚性外区和柔性内区，使其既牢固又可以反复折叠而不开裂。",
    ],
)
def test_short_real_suggestion_is_kept(replies, text):
    replies.queue += [_batch(text)]
    assert _generate() == [text]


@pytest.mark.parametrize("first", [_batch("..."), _batch()])
def test_asks_again_when_no_suggestion_is_left(replies, first):
    replies.queue += [first, _batch(REAL)]
    assert _generate() == [REAL]
    assert len(replies.calls) == 2


def test_fails_clearly_when_the_second_reply_is_empty_too(replies):
    replies.queue += [_batch("..."), _batch("...")]
    with pytest.raises(TrizAIError, match="no usable suggestions"):
        _generate()
    assert len(replies.calls) == 2


# --- Final step of --deep ---


def _synthesis(*descriptions):
    return {
        "verified_candidates": [],
        "any_satisfies_ifr": True,
        "synthesized_solutions": [
            {
                "title": f"Title {i}",
                "description": d,
                "principles_applied": [],
                "supersystem_changes": [],
                "ideality_score": 0.8,
                "supported_by_methods": [],
                "source_direction_titles": [],
            }
            for i, d in enumerate(descriptions, 1)
        ],
        "reasoning": "r",
    }


def _synthesize():
    def contradiction(improving, worsening):
        return TechnicalContradiction(
            improving_param_id=improving,
            improving_param_name="a",
            worsening_param_id=worsening,
            worsening_param_name="b",
            intensified_description="x",
        )

    problem = StructuredProblemModel(
        original_problem="o",
        reformulated_problem="r",
        technical_contradiction_1=contradiction(9, 31),
        technical_contradiction_2=contradiction(31, 9),
        ideal_final_result="ifr",
        resource_inventory=ResourceInventory(
            substances=[], fields=[], time_resources=[], space_resources=[]
        ),
        recommended_tools=["technical_contradiction"],
        reasoning="r",
    )
    result = LLMClient().verify_and_synthesize(problem, [], reasoning_effort="high")
    return [s.description for s in result.synthesized_solutions]


def test_deep_mode_drops_solutions_without_text(replies):
    replies.queue += [_synthesis("...", REAL)]
    assert _synthesize() == [REAL]
    assert len(replies.calls) == 1


def test_deep_mode_asks_again_with_the_same_limits(replies):
    replies.queue += [_synthesis("..."), _synthesis(REAL)]
    assert _synthesize() == [REAL]
    first, second = replies.calls
    for setting in ("model", "timeout", "max_completion_tokens", "reasoning_effort"):
        assert first[setting] == second[setting]


def test_deep_mode_accepts_a_reply_without_solutions(replies):
    """Every candidate may fail, so an empty list is an answer here."""
    replies.queue += [_synthesis()]
    assert _synthesize() == []
    assert len(replies.calls) == 1


def test_deep_mode_keeps_the_analysis_when_both_replies_are_empty(replies, caplog):
    """The results of the single methods took minutes and are still useful."""
    replies.queue += [_synthesis("..."), _synthesis("...")]
    assert _synthesize() == []
    assert len(replies.calls) == 2
    assert "no usable" in caplog.text
