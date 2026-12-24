"""Principles, parameters, separation principles and trends against the published lists.

The names and numbers were compared with Altshuller's pages and The TRIZ Journal on 2026-12-24.
"""

import hashlib

import pytest

from triz_ai.knowledge.parameters import get_parameter, load_parameters
from triz_ai.knowledge.principles import get_principle, load_principles
from triz_ai.knowledge.separation import load_separation_principles
from triz_ai.knowledge.trends import get_trend, load_evolution_trends
from triz_ai.llm import prompts


def _digest(items):
    text = "\n".join(f"{i.id} {i.name}" for i in items)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_numbers_and_names_have_not_changed():
    """The matrix and stored classifications refer to these numbers."""
    assert _digest(load_principles()) == "9541684f12a44c0a"
    assert _digest(load_parameters()[:39]) == "397bad6316bf0bd9"


def test_cheap_objects_replace_an_expensive_one():
    """Up to 0.24.0 the text said to replace an inexpensive object."""
    principle = get_principle(27)
    assert principle is not None
    for text in (principle.description, principle.sub_principles[0]):
        first_object = text.lower().split(" with ")[0]
        assert "expensive" in first_object
        assert "inexpensive" not in first_object


@pytest.mark.parametrize("load", [load_principles, load_parameters])
def test_texts_are_unique_and_not_empty(load):
    texts = [i.description for i in load()]
    assert len(set(texts)) == len(texts)
    assert all(len(t) > 30 for t in texts)


def test_harder_to_measure_is_the_problem_not_the_goal():
    parameter = get_parameter(37)
    assert parameter is not None
    assert "improv" in parameter.description.lower()


def test_combining_systems_is_a_way_to_separate():
    (scale,) = [s for s in load_separation_principles() if s.category == "separation_in_scale"]
    assert any("combine" in t.lower() and "systems" in t.lower() for t in scale.techniques)
    assert any(t in prompts.extract_physical_contradiction_prompt() for t in scale.techniques)


def test_micro_level_trend_ends_with_fields():
    trend = get_trend(4)
    assert trend is not None
    names = [s.name.lower() for s in trend.stages]
    assert "field" in names[-1]
    assert "atomic" in names[-2]
    assert all(
        [s.stage for s in t.stages] == list(range(1, len(t.stages) + 1))
        for t in load_evolution_trends()
    )


def test_descriptions_contain_the_sub_principles():
    """The step that writes the ideas only gets the description."""
    for p in load_principles():
        assert all(s in p.description for s in p.sub_principles), p.id


def test_principle_35_means_consistency_not_a_dimension():
    principle = get_principle(35)
    assert principle is not None
    assert "consistency" in principle.description
    assert "thickness" not in principle.description
