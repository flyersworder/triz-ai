"""Check added after the first round: patents against web without source mentions, two judges.

Usage: recheck.py [judge ...], by default the two judges that were used.

Known fault, kept as it ran: `kept` counts publication numbers as technical values, so nine answers
whose patent numbers were removed were wrongly rejected. panel.py has the corrected check.
"""

import collections
import re
import sys

import run
from panel import SOURCE
from pydantic import BaseModel

from triz_ai.llm.client import LLMClient


class Cleaned(BaseModel):
    answer: str


CLEAN = (
    "Copy the engineering answer, but remove every mention of where an idea comes from: patents, "
    "papers, studies, authors, companies, product names, publication numbers and phrases such as "
    "'as reported' or 'similar to the cited work'. Keep every technical detail, number, title and "
    "the numbering exactly as they are. Do not add, shorten or improve anything else."
)
client = LLMClient()
answers = {(a["n"], a["version"], a["run"]): a["answer"] for a in run.load("answers.json")}
keys = [k for k in answers if k[1] in "BC" and k[2] < 2]


def clean(key):
    text, problem = answers[key[:3]], None
    for _ in range(4):
        try:
            out = client._complete(CLEAN, text, Cleaned, max_tokens=8192).answer.strip()
        except Exception as error:
            problem = error
            print("retry", key, str(error)[:80])
            continue
        problem = None
        numbers = lambda t: set(re.findall(r"\d+(?:\.\d+)?", t))  # noqa: E731
        kept = len(numbers(out) & numbers(text)) / max(len(numbers(text)), 1)
        if 0.75 < len(out) / len(text) < 1.05 and kept > 0.7 and not SOURCE.search(out):
            break
    else:
        if problem:  # the model could not be reached, which says nothing about the text
            raise problem
        out = None
    return {"n": key[0], "version": key[1], "run": key[2], "answer": out, "of": key[3]}


jobs = {(*k, run.digest(answers[k])): (*k, run.digest(answers[k])) for k in keys}
rows = run.fill(
    "recheck-answers.json", jobs, lambda a: (a["n"], a["version"], a["run"], a["of"]), clean, 30
)
cleaned = {(a["n"], a["version"], a["run"]): a["answer"] for a in rows}
rows = [a for a in rows if a["answer"]]
print("could not be cleaned:", [k for k, t in cleaned.items() if t is None])
ratio = {
    v: sum(len(cleaned[k]) for k in keys if k[1] == v and cleaned[k])
    / sum(len(answers[k]) for k in keys if k[1] == v and cleaned[k])
    for v in "BC"
}
print("length kept:", {k: round(r, 3) for k, r in ratio.items()})
run.PAIRS = [("B", "C")]
real_ask = run.ask
result = run.load("recheck.json") if (run.HERE / "recheck.json").exists() else {}
for judge in sys.argv[1:] or [run.JUDGE, "openrouter/openai/gpt-6.2-sol"]:
    run.JUDGE = judge
    run.cost.clear()
    run.ask = lambda s, u, schema: (
        run.Match(reason="", match="no") if schema is run.Match else real_ask(s, u, schema)
    )
    name = f"recheck-{judge.split('/')[-1]}.json"
    out = [v for v in run.judge(rows, name) if v["kind"] == "pair"]
    result[judge] = out
    votes = collections.defaultdict(collections.Counter)
    for v in out:
        votes[v["n"]][v["won"]] += 1
    left = sum(c["left"] > c["right"] for c in votes.values())
    right = sum(c["right"] > c["left"] for c in votes.values())
    from score import sign_test

    print(
        judge,
        "patents",
        left,
        "web",
        right,
        "tie",
        len(votes) - left - right,
        "p=%.3f" % sign_test(left, right),
        dict(sum(votes.values(), collections.Counter())),
    )
run.save("recheck.json", result)
