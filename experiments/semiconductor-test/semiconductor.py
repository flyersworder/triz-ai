"""Su-Field ideas with and without semiconductor examples. See plan.md.

Usage: uv run python semiconductor.py problems
       uv run python semiconductor.py write plain|examples
       uv run python semiconductor.py compare    needs no model calls with the saved files
"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "quality-test"))
os.environ["QUALITY_FOLDER"] = HERE.name

import quality  # noqa: E402
from quality import run  # noqa: E402

from triz_ai.engine import su_field  # noqa: E402
from triz_ai.engine.router import route  # noqa: E402
from triz_ai.knowledge.solutions import load_standard_solutions  # noqa: E402
from triz_ai.llm import prompts  # noqa: E402
from triz_ai.llm.client import LLMClient  # noqa: E402

quality.LIMIT = 1.0
# One file for each step, because the two versions are written at the same time
quality.ledger = HERE / f"cost-{'-'.join(sys.argv[1:])}.json"
if quality.ledger.exists():
    quality.spent.update(json.loads(quality.ledger.read_text()))
    quality.other_costs -= sum(quality.spent.values())


def write_problems():
    system = (
        "You write realistic engineering problems for a test. Each has 1 to 3 plain sentences, "
        "as an engineer would type them into a tool: the system, what goes wrong or is wanted, "
        "and why the obvious way is not good enough. Never hint at a solution. All problems come "
        "from semiconductors: spread them over device design, wafer processing, wafer handling, "
        "packaging, test and inspection, and power electronics. Each has a different topic."
    )
    user = (
        "Write exactly 10 problems of this kind: " + quality.METHODS["su_field"] + ". Part {}: {}."
    )
    parts = (
        "something is hard to detect, inspect or measure",
        "an interaction is weak or harmful",
    )
    rows = []
    for n, part in enumerate(parts, 1):
        found = run.ask(system, user.format(n, part), quality.Problems, model=quality.WRITER)
        assert len(found.problems) == 10
        rows += [p.model_dump() for p in found.problems]
    save = [{"id": f"semi-{i}", "method": "su_field"} | r for i, r in enumerate(rows, 1)]
    run.save("problems.json", save)


def write(label):
    if label == "examples":
        examples = json.loads((HERE / "examples.json").read_text())
        with_examples = [
            s.model_copy(
                update={"description": f"{s.description} Semiconductor example: {examples[s.id]}."}
            )
            for s in load_standard_solutions()
        ]
        su_field.load_standard_solutions = lambda: with_examples
        prompts.load_standard_solutions = lambda: with_examples
    count = prompts.su_field_analysis_prompt().count("Semiconductor example:")
    assert count == {"plain": 0, "examples": 76}[label]

    def one(p):
        for attempt in range(4):
            start = time.time()
            try:
                r = route(p["problem"], LLMClient(), None, method="su_field")
                if sum(d["kind"] == "inventive" for d in r.solution_directions) < 2:
                    raise ValueError(f"too few ideas, {r.suggestions_error}")
                return {
                    **{k: p[k] for k in ("id", "method", "problem")},
                    "standards": [[s["id"], s["name"]] for s in r.details["standard_solutions"]],
                    "ideas": r.solution_directions,
                    "seconds": round(time.time() - start),
                }
            except Exception as error:
                print("retry", p["id"], str(error)[:150], flush=True)
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))

    jobs = {p["id"]: p for p in run.load("problems.json")}
    rows = run.fill(f"answers-{label}.json", jobs, lambda a: a["id"], one, 10)
    print(label, "seconds: median", sorted(r["seconds"] for r in rows)[len(rows) // 2])


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "problems":
        write_problems()
    elif step == "write":
        write(sys.argv[2])
    else:
        quality.compare("examples", "examples", "plain")
        print("cost of the judges", round(sum(quality.spent.values()), 2))
