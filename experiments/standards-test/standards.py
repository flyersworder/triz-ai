"""Su-Field ideas with the old and the published standard solutions. See plan.md.

Usage: uv run python standards.py write old|new    with the code of that version
       uv run python standards.py compare          needs no model calls with the saved files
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

import triz_ai  # noqa: E402
from triz_ai.engine.router import route  # noqa: E402
from triz_ai.knowledge.solutions import load_standard_solutions  # noqa: E402
from triz_ai.llm.client import LLMClient  # noqa: E402

quality.LIMIT = 1.0
# One file for each step, because the two versions are written at the same time
quality.ledger = HERE / f"cost-{'-'.join(sys.argv[1:])}.json"
if quality.ledger.exists():
    quality.spent.update(json.loads(quality.ledger.read_text()))
    quality.other_costs -= sum(quality.spent.values())


def write(label):
    count = len(load_standard_solutions())
    print(label, triz_ai.__file__, count, "standards", flush=True)
    assert count == {"old": 55, "new": 76}[label], "wrong version of the code"
    problems = json.loads((HERE.parent / "quality-test" / "problems.json").read_text())
    jobs = {
        f"{p['id']}/{n}": {**p, "id": f"{p['id']}/{n}"}
        for p in problems
        if p["method"] == "su_field"
        for n in (1, 2)
    }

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

    rows = run.fill(f"answers-{label}.json", jobs, lambda a: a["id"], one, 10)
    print(label, "seconds: median", sorted(r["seconds"] for r in rows)[len(rows) // 2])
    print(label, "standards for each answer", sum(len(r["standards"]) for r in rows) / len(rows))


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(sys.argv[2])
    else:
        quality.compare("lists", "new", "old")
        print("cost of the judges", round(sum(quality.spent.values()), 2))
