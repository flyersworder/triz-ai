"""`--ideas practical|inventive|both`: two kinds of ideas from separate calls."""

import threading
import time
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console
from typer.testing import CliRunner

from triz_ai import cli
from triz_ai.engine import router
from triz_ai.engine.analyzer import AnalysisResult
from triz_ai.engine.router import route
from triz_ai.llm.client import (
    LLMClient,
    ProviderUnavailableError,
    SolutionDirection,
    SolutionDirectionBatch,
    TrizAIError,
)
from triz_ai.tools import ResearchTool


def _direction(title):
    return SolutionDirection(title=title, description=f"How {title} works", principles_applied=[])


@pytest.fixture
def llm():
    llm = MagicMock()
    llm.classify_problem.return_value = MagicMock(
        primary_method="technical_contradiction", secondary_method=None, confidence=0.9
    )
    llm.formulate_ifr.return_value = MagicMock(ideal_result="ideal")
    llm.practical_directions.return_value = SolutionDirectionBatch(
        directions=[_direction("bolt"), _direction("glue")]
    )
    llm.check_ideas.side_effect = lambda _, ideas, avoid: SolutionDirectionBatch(directions=ideas)
    return llm


@pytest.fixture
def triz(monkeypatch):
    """A stand-in for the TRIZ pipeline."""

    def run(problem, ifr, llm, store, research_tools=None):
        return AnalysisResult(
            problem=problem, solution_directions=[_direction("bellows").model_dump()]
        )

    pipeline = MagicMock(side_effect=run)
    monkeypatch.setattr(router, "_get_pipeline", lambda method: pipeline)
    return pipeline


def _ideas(result):
    return [(d["kind"], d["title"]) for d in result.solution_directions]


INVENTIVE = [("inventive", "bellows")]
PRACTICAL = [("practical", "bolt"), ("practical", "glue")]


# --- What runs ---


def test_both_kinds_are_the_default(llm, triz):
    """The TRIZ ideas stay first, so code that takes the first ones still gets them."""
    assert _ideas(route("p", llm)) == INVENTIVE + PRACTICAL


def test_inventive_shows_no_practical_ideas(llm, triz):
    """They are still written, because the check replaces inventive ideas that repeat them."""
    assert _ideas(route("p", llm, ideas="inventive")) == INVENTIVE


def test_practical_runs_no_triz(llm, triz):
    result = route("p", llm, ideas="practical")
    assert _ideas(result) == PRACTICAL
    assert result.method == "plain_prompt"
    triz.assert_not_called()
    llm.classify_problem.assert_not_called()
    llm.formulate_ifr.assert_not_called()


def test_the_name_is_forgiving(llm, triz):
    assert _ideas(route("p", llm, ideas=" Practical ")) == PRACTICAL


@pytest.mark.parametrize(
    "options",
    [{"ideas": "novel"}, {"method": "nonsense"}, {"ideas": "practical", "method": "trimming"}],
)
def test_wrong_options_fail_before_any_call(llm, triz, options):
    with pytest.raises(ValueError):
        route("p", llm, **options)
    assert llm.mock_calls == []


def test_both_run_at_the_same_time(llm, triz):
    """Each side waits until the other one has started."""
    together = threading.Barrier(2, timeout=5)

    def practical(problem):
        together.wait()
        return SolutionDirectionBatch(directions=[_direction("bolt")])

    def classify(problem, model=None):
        together.wait()
        return MagicMock(primary_method="trimming", secondary_method=None, confidence=0.9)

    llm.practical_directions.side_effect = practical
    llm.classify_problem.side_effect = classify
    assert _ideas(route("p", llm)) == [*INVENTIVE, ("practical", "bolt")]


# --- One side fails ---


def test_triz_ideas_survive_a_failure_of_the_practical_ones(llm, triz):
    llm.practical_directions.side_effect = TrizAIError("no text")
    result = route("p", llm)
    assert _ideas(result) == INVENTIVE
    assert result.practical_error == "no text"


@pytest.mark.parametrize("step", ["pipeline", "classify"])
def test_practical_ideas_survive_a_failure_of_triz(llm, triz, step):
    failing = triz if step == "pipeline" else llm.classify_problem
    failing.side_effect = TrizAIError("bad contradiction")
    result = route("p", llm)
    assert _ideas(result) == PRACTICAL
    assert result.method == "plain_prompt"
    assert result.suggestions_error == "bad contradiction"


@pytest.mark.parametrize("ideas", ["practical", "both"])
def test_nothing_left_is_an_error(llm, triz, ideas):
    llm.practical_directions.side_effect = ProviderUnavailableError("down")
    triz.side_effect = ProviderUnavailableError("down")
    with pytest.raises(ProviderUnavailableError):
        route("p", llm, ideas=ideas)


def test_the_analysis_is_kept_without_any_ideas(llm, triz):
    """Pipelines catch a failure while writing ideas, and the analysis is still useful."""
    triz.side_effect = None
    triz.return_value = AnalysisResult(problem="p", reasoning="why", suggestions_error="limit")
    llm.practical_directions.side_effect = ProviderUnavailableError("down")
    result = route("p", llm)
    assert result.reasoning == "why"
    assert result.solution_directions == []
    assert (result.suggestions_error, result.practical_error) == ("limit", "down")


def test_an_interrupt_does_not_wait_for_the_practical_ideas(llm, triz):
    """Ctrl-C must work, although the other call can take minutes."""
    release = threading.Event()
    llm.practical_directions.side_effect = lambda problem: release.wait(10)
    triz.side_effect = KeyboardInterrupt
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        route("p", llm)
    assert time.monotonic() - start < 2
    assert all(t.daemon for t in threading.enumerate() if t.name.startswith("practical"))
    release.set()


# --- Research tools ---


@pytest.mark.parametrize(
    ("ideas", "expected"),
    [
        ("both", ["bellows", "bolt", "glue"]),
        ("practical", ["bolt", "glue"]),
        ("inventive", ["bellows"]),
    ],
)
def test_enrichment_tools_run_once_and_see_all_ideas(llm, triz, ideas, expected):
    seen = []

    def enrich(query, context):
        seen.append([d["title"] for d in context["solution_directions"]])
        return [{"title": "t", "content": "c"}]

    tool = ResearchTool(name="e", description="d", fn=enrich, stages=["search", "enrichment"])
    result = route("p", llm, research_tools=[tool], ideas=ideas)
    assert seen == [expected]
    assert len(result.enrichment) == 1
    if ideas != "practical":  # the pipeline gets the tool without the stage that runs later
        assert [t.stages for t in triz.call_args.kwargs["research_tools"]] == [["search"]]
    assert tool.stages == ["search", "enrichment"]


def test_enrichment_tools_get_the_rewritten_problem(llm, triz):
    """Root cause analysis rewrites vague problems, and the ideas are for the new text."""
    triz.side_effect = lambda *_, **__: AnalysisResult(
        problem="the real problem", solution_directions=[_direction("bellows").model_dump()]
    )
    queries = []
    tools = [
        ResearchTool(
            name="c", description="d", stages=["context"], fn=lambda *_: [{"content": "x"}]
        ),
        ResearchTool(
            name="e",
            description="d",
            stages=["enrichment"],
            fn=lambda q, _: queries.append(q) or [],
        ),
    ]
    route("vague", llm, research_tools=tools)
    triz.side_effect = lambda problem, *_, **__: AnalysisResult(problem=problem)
    route("clear", llm, research_tools=tools)
    assert queries == ["the real problem", "clear"]


def test_practical_ideas_get_the_text_of_context_tools(llm, triz):
    tool = ResearchTool(
        name="c", description="d", fn=lambda q, c: [{"content": "max 3 mm"}], stages=["context"]
    )
    route("p", llm, research_tools=[tool], ideas="practical")
    assert "max 3 mm" in llm.practical_directions.call_args.args[0]


# --- The call to the model ---


def _client(monkeypatch, *replies):
    queue, prompts = list(replies), []

    def complete(self, system, user, schema, **kwargs):
        prompts.append(system + "\n" + user)
        return schema.model_validate(queue.pop(0))

    monkeypatch.setattr(LLMClient, "_complete", complete)
    return SimpleNamespace(client=LLMClient(), prompts=prompts)


def _reply(*descriptions):
    return {"directions": [{"title": "T", "description": d} for d in descriptions]}


REAL = "Clamp the plate with two bolts and a rubber washer, so that it can move a little."


def test_the_prompt_has_the_problem_and_no_triz(monkeypatch):
    state = _client(monkeypatch, _reply(REAL))
    batch = state.client.practical_directions("hold the plate")
    assert [d.description for d in batch.directions] == [REAL]
    assert batch.directions[0].principles_applied == []
    assert "hold the plate" in state.prompts[0]
    assert "TRIZ" not in state.prompts[0]


def test_practical_ideas_without_text_are_asked_for_again(monkeypatch):
    state = _client(monkeypatch, _reply("..."), _reply(REAL, "..."))
    assert len(state.client.practical_directions("p").directions) == 1
    state = _client(monkeypatch, _reply("..."), _reply())
    with pytest.raises(TrizAIError):
        state.client.practical_directions("p")


# --- Command line ---


def _shown(monkeypatch, result, *args):
    out = StringIO()
    called = MagicMock(return_value=result)
    monkeypatch.setattr(router, "route", called)
    monkeypatch.setattr(cli, "_get_store", MagicMock())
    monkeypatch.setattr(cli, "_get_llm_client", MagicMock())
    monkeypatch.setattr(cli, "console", Console(file=out, width=200))
    code = CliRunner().invoke(cli.app, ["analyze", "p", *args]).exit_code
    return SimpleNamespace(text=out.getvalue(), code=code, route=called)


def _result(*kinds, **fields):
    directions = [_direction(f"idea {k}").model_dump() | {"kind": k} for k in kinds]
    return AnalysisResult(problem="p", solution_directions=directions, **fields)


def test_the_output_labels_both_groups(monkeypatch):
    shown = _shown(monkeypatch, _result("inventive", "practical"))
    inventive, practical = shown.text.index("Inventive ideas"), shown.text.index("Practical ideas")
    assert inventive < shown.text.index("idea inventive") < practical
    assert practical < shown.text.index("idea practical")
    assert "without TRIZ" in shown.text
    assert shown.route.call_args.kwargs["ideas"] == "both"


def test_the_output_names_what_is_missing(monkeypatch):
    text = _shown(monkeypatch, _result("inventive", practical_error="slow [model]")).text
    assert "slow [model]" in text
    failed = _result("practical", method="plain_prompt", suggestions_error="bad pair")
    text = _shown(monkeypatch, failed).text
    assert "bad pair" in text
    assert "idea practical" in text


@pytest.mark.parametrize("args", [[], ["--format", "json"]])
def test_no_ideas_at_all_is_a_failure_of_the_command(monkeypatch, args):
    failed = _result(reasoning="why", suggestions_error="limit", practical_error="down")
    shown = _shown(monkeypatch, failed, *args)
    assert shown.code == 1
    if not args:
        assert "why" in shown.text and "limit" in shown.text and "down" in shown.text
    assert _shown(monkeypatch, _result("inventive", practical_error="down"), *args).code == 0


def test_text_in_square_brackets_is_shown(monkeypatch):
    """Rich reads [..] as a style and would swallow it."""
    result = _result("practical", method="plain_prompt")
    result.solution_directions[0]["description"] = "Use layers in [red] and [0/90] order."
    assert "Use layers in [red] and [0/90] order." in _shown(monkeypatch, result).text


def test_practical_output_has_no_patent_advice(monkeypatch):
    shown = _shown(
        monkeypatch, _result("practical", method="plain_prompt"), "--ideas", "practical"
    )
    assert shown.route.call_args.kwargs["ideas"] == "practical"
    assert "patent" not in shown.text.lower()


@pytest.mark.parametrize(
    "args",
    [
        ["--ideas", "novel"],
        ["--ideas", "both", "--deep"],
        ["--ideas", "practical", "--method", "trimming"],
    ],
)
def test_wrong_options_are_refused(monkeypatch, args):
    shown = _shown(monkeypatch, _result("inventive"), *args)
    assert shown.code == 1
    assert "--ideas" in shown.text
    shown.route.assert_not_called()
