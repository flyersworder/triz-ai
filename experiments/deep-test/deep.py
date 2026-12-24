"""A simpler --deep against the normal mode. See plan.md.

Usage: uv run python deep.py tune LABEL    on the 20 problems of quality-test
       uv run python deep.py test LABEL    on 30 new problems (never run)

With the saved files, "tune simple1" and "tune simple2" only recompute the results.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "quality-test"))
os.environ["QUALITY_FOLDER"] = HERE.name

import quality  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from quality import run  # noqa: E402

from triz_ai.engine.router import route  # noqa: E402
from triz_ai.llm.client import LLMClient, SolutionDirection  # noqa: E402
from triz_ai.tools import add_context  # noqa: E402

quality.LIMIT = 2.0


class Selection(BaseModel):
    reasoning: str
    numbers: list[int]


SELECT = (
    "You are a critical senior engineer. From the numbered ideas for a technical problem, pick the "
    "three that would help the most. Each must solve the stated problem, work physically, and be "
    "realistic to build within the limits of the problem. Prefer mechanisms that are proven in a "
    "similar use, need few new parts, and do not depend on behavior that nobody has shown yet. "
    "None of the ideas is an obvious one, so do not pick one for being unusual. The three must have different central mechanisms. Leave out ideas that "
    "only measure or document, unless the problem asks for that.\n\n"
    'Respond with JSON: {"reasoning": "<two sentences>", "numbers": [<best>, <second>, <third>]}'
)


def analysis_text(m):
    lines = [f"Ideal result: {m.ideal_final_result}"]
    for i, c in enumerate((m.technical_contradiction_1, m.technical_contradiction_2), 1):
        lines.append(
            f"Conflict {i}: improving '{c.improving_param_name}' worsens "
            f"'{c.worsening_param_name}'. {c.intensified_description}"
        )
    if p := m.physical_contradiction:
        lines.append(f"Core of it: {p.property}. {p.macro_requirement} {p.micro_requirement}")
    r = m.resource_inventory
    for name in ("substances", "fields", "time_resources", "space_resources"):
        lines.append(f"Available {name.replace('_', ' ')}: {'; '.join(getattr(r, name))}")
    return "\n".join(lines)


def simpler_deep(problem):
    from triz_ai.engine import ariz  # needs triz-ai 0.23.0 or earlier

    client = LLMClient()
    with ThreadPoolExecutor(5) as pool:
        practical = pool.submit(client.practical_directions, problem)
        model = client.deep_reformulate(problem)
        text = add_context(problem, [{"content": analysis_text(model)}])

        def one(method):
            fn = ariz._get_pipeline_fn(method)
            found = fn(text, model.ideal_final_result, client, None).solution_directions
            ideas = [SolutionDirection.model_validate(d) for d in found]
            avoid = practical.result().directions
            return client.check_ideas(problem, ideas, avoid=avoid).directions if ideas else []

        ideas = [i for batch in pool.map(one, ariz._select_tools(model)) for i in batch]
    listed = "\n\n".join(f"{i}. {d.title}: {d.description}" for i, d in enumerate(ideas, 1))
    picked = client._complete(SELECT, f"Problem: {problem}\n\nIdeas:\n{listed}", Selection)
    numbers = [n for n in dict.fromkeys(picked.numbers) if 1 <= n <= len(ideas)][:3]
    if len(numbers) < 3:
        raise ValueError(f"picked only {picked.numbers} of {len(ideas)}")
    return [ideas[n - 1] for n in numbers], [i.model_dump() for i in ideas]


def write(label, problems, version):
    def one(p):
        for attempt in range(3):
            start = time.time()
            row = {k: p[k] for k in ("id", "method", "problem")}
            try:
                if version == "normal":
                    result = route(p["problem"], LLMClient(), None, method=p["method"])
                    row["ideas"] = result.solution_directions
                    if sum(d["kind"] == "inventive" for d in row["ideas"]) < 2:
                        raise ValueError("too few ideas")
                else:
                    ideas, row["pool"] = simpler_deep(p["problem"])
                    row["ideas"] = [d.model_dump() | {"kind": "inventive"} for d in ideas]
                return row | {"seconds": round(time.time() - start)}
            except Exception as error:
                print("retry", p["id"], str(error)[:150], flush=True)
                if attempt == 2:
                    raise

    jobs = {p["id"]: p for p in problems}
    rows = run.fill(f"answers-{label}.json", jobs, lambda a: a["id"], one, 8)
    print(label, "seconds: median", sorted(r["seconds"] for r in rows)[len(rows) // 2])


def main():
    step, label = sys.argv[1:3]
    if step == "tune":
        saved = json.loads((HERE.parent / "quality-test" / "answers-final.json").read_text())
        deep = json.loads((HERE.parent / "quality-test" / "answers-deep.json").read_text())
        ids = {a["id"] for a in deep}
        run.save("answers-normal-tune.json", [a for a in saved if a["id"] in ids])
        problems, other = [a for a in saved if a["id"] in ids], "normal-tune"
    else:
        if not (HERE / "problems.json").exists():
            quality.write_problems()  # 10 for each method, the first 5 are used
        problems = [p for p in run.load("problems.json") if p["set"] == "first"]
        other = "normal"
        write(other, problems, "normal")
    write(label, problems, "simpler")
    quality.compare(f"{step}-{label}", label, other)
    print("cost", round(sum(quality.spent.values()), 2))


if __name__ == "__main__":
    main()
