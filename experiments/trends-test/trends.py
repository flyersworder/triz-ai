"""Ideas with different versions of the evolution trends. See plan.md.

Usage: uv run python trends.py problems                   write the 10 new problems
       uv run python trends.py write old|stages|flow
       uv run python trends.py compare stages old         needs no model calls with the saved files
       uv run python trends.py compare flow stages
"""

import collections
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

from triz_ai.engine.router import route  # noqa: E402
from triz_ai.knowledge.trends import EvolutionTrend  # noqa: E402
from triz_ai.llm import prompts  # noqa: E402
from triz_ai.llm.client import LLMClient  # noqa: E402

quality.LIMIT = 1.0
# One file for each step, because the versions are written at the same time
quality.ledger = HERE / f"cost-{'-'.join(sys.argv[1:])}.json"
if quality.ledger.exists():
    quality.spent.update(json.loads(quality.ledger.read_text()))
    quality.other_costs -= sum(quality.spent.values())


def write_problems():
    system = (
        "You write realistic engineering problems for a test. Each has 1 to 3 plain sentences, "
        "as an engineer would type them into a tool: the system, what goes wrong or is wanted, "
        "and why the obvious way is not good enough. Never hint at a solution. Use 10 different "
        "fields, such as rail vehicles, printing, agriculture, textiles, telecommunications, "
        "heating and cooling, shipbuilding, optics, packaging, mining. No batteries."
    )
    user = f"Write exactly 10 problems of this kind: {quality.METHODS['trends']}."
    new = run.ask(system, user, quality.Problems, model=quality.WRITER).problems
    assert len(new) == 10
    old = json.loads((HERE.parent / "quality-test" / "problems.json").read_text())
    rows = [{k: p[k] for k in ("id", "field", "problem")} for p in old if p["method"] == "trends"]
    rows += [{"id": f"trends-{i}"} | p.model_dump() for i, p in enumerate(new, 11)]
    run.save("problems.json", rows)


def write(label):
    trends = [EvolutionTrend(**t) for t in json.loads((HERE / f"trends-{label}.json").read_text())]
    prompts.load_evolution_trends = lambda: trends
    assert ("9. Better flows" in prompts.trends_analysis_prompt()) == (label == "flow")
    jobs = {p["id"]: p for p in run.load("problems.json")}

    def one(p):
        for attempt in range(4):
            start = time.time()
            try:
                r = route(p["problem"], LLMClient(), None, method="trends")
                if sum(d["kind"] == "inventive" for d in r.solution_directions) < 2:
                    raise ValueError(f"too few ideas, {r.suggestions_error}")
                return {
                    "id": p["id"],
                    "problem": p["problem"],
                    "current_stage": r.details["current_stage"],
                    "predictions": r.details["predictions"],
                    "ideas": r.solution_directions,
                    "seconds": round(time.time() - start),
                }
            except Exception as error:
                print("retry", p["id"], str(error)[:150], flush=True)
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))

    rows = run.fill(f"answers-{label}.json", jobs, lambda a: a["id"], one, 8)
    print(label, "seconds: median", sorted(r["seconds"] for r in rows)[len(rows) // 2])
    chosen = collections.Counter(r["current_stage"]["trend_name"] for r in rows)
    print(label, "chosen trends:", dict(chosen.most_common()))


if __name__ == "__main__":
    if sys.argv[1] == "problems":
        write_problems()
    elif sys.argv[1] == "write":
        write(sys.argv[2])
    else:
        quality.compare(f"{sys.argv[2]}-{sys.argv[3]}", sys.argv[2], sys.argv[3])
