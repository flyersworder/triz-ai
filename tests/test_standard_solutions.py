"""The standard solutions must be the published 76, with the published numbers.

Up to 0.23.0 there were 55, and 32 of them had a number that means something else.
"""

from unittest.mock import MagicMock

import pytest

from triz_ai.engine.su_field import analyze_su_field
from triz_ai.knowledge.solutions import load_standard_solutions
from triz_ai.llm import prompts
from triz_ai.llm.client import (
    SolutionDirection,
    SolutionDirectionBatch,
    StandardSolution,
    SuFieldResult,
)

# How many standards each group has. 5.1.1 has nine parts, but counts once.
GROUPS = {
    **{"1.1": 8, "1.2": 5},
    **{"2.1": 2, "2.2": 6, "2.3": 3, "2.4": 12},
    **{"3.1": 5, "3.2": 1},
    **{"4.1": 3, "4.2": 4, "4.3": 3, "4.4": 5, "4.5": 2},
    **{"5.1": 4, "5.2": 3, "5.3": 5, "5.4": 2, "5.5": 3},
}


def test_numbers_are_the_published_ones_in_order():
    expected = [f"{group}.{i}" for group, n in GROUPS.items() for i in range(1, n + 1)]
    assert len(expected) == 76
    assert [s.id for s in load_standard_solutions()] == expected


@pytest.mark.parametrize(
    ("number", "word"),
    [
        # These had the content of another standard, or of none
        ("1.1.5", "environment"),
        ("1.1.6", "excess"),
        ("1.1.7", "linked"),
        ("1.1.8", "protect"),
        ("2.1.1", "chain"),
        ("2.1.2", "second field"),
        ("2.2.1", "control"),
        ("2.2.2", "particles"),
        ("2.4.3", "magnetic liquid"),
        ("2.4.6", "environment"),
        ("2.4.12", "electrorheological"),
        ("4.2.3", "environment"),
        ("4.3.2", "resonan"),
        ("4.4.2", "ferromagnetic particles"),
        ("4.5.1", "several measuring systems"),
        ("4.5.2", "derivative"),
        ("5.1.4", "foam"),
        ("5.2.2", "environment"),
        ("5.3.4", "two phases"),
        ("5.4.2", "critical"),
        ("5.5.1", "breaking"),
    ],
)
def test_content_belongs_to_the_number(number, word):
    (solution,) = [s for s in load_standard_solutions() if s.id == number]
    assert word in f"{solution.name} {solution.description}".lower()


def test_names_are_unique_and_every_entry_is_complete():
    solutions = load_standard_solutions()
    assert len({s.name for s in solutions}) == 76
    assert all(len(s.description) > 40 and len(s.applicability) > 20 for s in solutions)
    assert all(s.class_id == int(s.id[0]) for s in solutions)
    assert len({(s.class_id, s.class_name) for s in solutions}) == 5


def test_prompt_lists_all_of_them():
    prompt = prompts.su_field_analysis_prompt()
    assert all(f"  {s.id}. {s.name}" in prompt for s in load_standard_solutions())


def _analyze(*recommended):
    llm = MagicMock()
    llm.analyze_su_field.return_value = SuFieldResult(
        substances=["A", "B"],
        field="Thermal",
        problem_type="harmful",
        standard_solutions=[
            StandardSolution(id=i, name=n, applicability=a) for i, n, a in recommended
        ],
    )
    llm.generate_solution_directions.return_value = SolutionDirectionBatch(
        directions=[SolutionDirection(title="t", description="d", principles_applied=[])]
    )
    return llm, analyze_su_field("problem", None, llm)


def _name(number):
    return next(s.name for s in load_standard_solutions() if s.id == number)


@pytest.mark.parametrize("written", ["1.2.1", "Standard 1.2.1", "1.2.1."])
def test_the_name_comes_from_our_list(written):
    _, result = _analyze((written, "Invented name", "why"))
    assert result.details["standard_solutions"] == [
        {"id": "1.2.1", "name": _name("1.2.1"), "applicability": "why"}
    ]


@pytest.mark.parametrize("wrong_number", ["1.2.6", "1.2.1", ""])
@pytest.mark.parametrize("change", [str, str.upper, lambda name: f" {name}. "])
def test_an_exact_name_wins_over_a_wrong_number(wrong_number, change, caplog):
    _, result = _analyze((wrong_number, change(_name("1.2.4")), "why"))
    assert result.details["standard_solutions"] == [
        {"id": "1.2.4", "name": _name("1.2.4"), "applicability": "why"}
    ]
    assert "1.2.4" in caplog.text


def test_unknown_and_repeated_numbers_are_dropped():
    _, result = _analyze(
        ("1.2.1", "x", "first"), ("9.9.9", "x", "y"), ("2.4.13", "x", "y"), ("1.2.1", "x", "again")
    )
    assert [s["applicability"] for s in result.details["standard_solutions"]] == ["first"]


def test_ideas_get_the_meaning_of_the_standard_and_why_it_fits():
    llm, _ = _analyze(("1.1.6", "x", "The dose is too small to control."))
    (principle,) = llm.generate_solution_directions.call_args.kwargs["principles"]
    assert principle["name"] == _name("1.1.6")
    assert "excess" in principle["description"]
    assert "The dose is too small to control." in principle["description"]


@pytest.mark.parametrize("recommended", [[], [("9.9.9", "x", "y")]])
def test_says_so_when_there_is_no_known_solution(recommended):
    llm, result = _analyze(*recommended)
    llm.generate_solution_directions.assert_not_called()
    assert "standard solution" in result.suggestions_error
