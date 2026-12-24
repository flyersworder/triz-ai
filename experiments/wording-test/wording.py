"""Ideas with the old and the new texts of the TRIZ data. See plan.md.

Usage: uv run python wording.py write old|new    with the code of that version
       uv run python wording.py compare          needs no model calls with the saved files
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

import triz_ai  # noqa: E402
from triz_ai.engine.router import route  # noqa: E402
from triz_ai.knowledge.principles import load_principles  # noqa: E402
from triz_ai.llm.client import LLMClient  # noqa: E402

METHODS = ("technical_contradiction", "physical_contradiction", "trends")
quality.LIMIT = 1.0
# One file for each step, because the two versions are written at the same time
quality.ledger = HERE / f"cost-{'-'.join(sys.argv[1:])}.json"
if quality.ledger.exists():
    quality.spent.update(json.loads(quality.ledger.read_text()))
    quality.other_costs -= sum(quality.spent.values())


def write(label):
    is_old = "Replace an inexpensive object" in load_principles()[26].description
    print(label, triz_ai.__file__, flush=True)
    assert is_old == (label == "old"), "wrong version of the code"
    problems = json.loads((HERE.parent / "quality-test" / "problems.json").read_text())
    jobs = {p["id"]: p for p in problems if p["method"] in METHODS}

    def one(p):
        for attempt in range(4):
            start = time.time()
            try:
                r = route(p["problem"], LLMClient(), None, method=p["method"])
                if sum(d["kind"] == "inventive" for d in r.solution_directions) < 2:
                    raise ValueError(f"too few ideas, {r.suggestions_error}")
                return {
                    **{k: p[k] for k in ("id", "method", "problem")},
                    "contradiction": [
                        (x or {}).get("id") for x in (r.improving_param, r.worsening_param)
                    ],
                    "principles": [x["name"] for x in r.recommended_principles],
                    "ideas": r.solution_directions,
                    "seconds": round(time.time() - start),
                }
            except Exception as error:
                print("retry", p["id"], str(error)[:150], flush=True)
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))

    rows = run.fill(f"answers-{label}.json", jobs, lambda a: a["id"], one, 12)
    print(label, "seconds: median", sorted(r["seconds"] for r in rows)[len(rows) // 2])


def by_method():
    """The same count as in quality.compare, for each method."""
    votes = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in run.load("compare-texts.json"):
        votes[r["word"], r["id"]][r["model"]].append(r["won"])
    table = collections.defaultdict(collections.Counter)
    for (word, i), models in votes.items():
        w = []
        for v in models.values():
            c = collections.Counter(v)
            w.append("new" if c["new"] > c["old"] else "old" if c["old"] > c["new"] else "tie")
        winner = next((s for s in ("new", "old") if w.count(s) >= 2), "tie")
        table[word, i.rsplit("-", 1)[0]][winner] += 1
    for (word, method), c in sorted(table.items()):
        print(f"{word:7} {method:24} new {c['new']}, old {c['old']}, tie {c['tie']}")


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(sys.argv[2])
    else:
        quality.compare("texts", "new", "old")
        by_method()
        print("cost of the judges", round(sum(quality.spent.values()), 2))
