"""Only the known-solution check of run.py, for the current folder."""

import collections
from concurrent.futures import ThreadPoolExecutor

import run

questions = {q["n"]: q for q in run.load("questions.json")}


def one(a):
    q = questions[a["n"]]
    user = f"PROBLEM: {q['question']}\n\nKNOWN SOLUTION: {q['solution']}\n\nANSWER:\n{a['answer']}"
    m = run.ask(run.MATCH, user, run.Match)
    return {
        "n": a["n"],
        "version": a["version"],
        "run": a["run"],
        "match": m.match,
        "reason": m.reason,
    }


with ThreadPoolExecutor(25) as pool:
    out = list(pool.map(one, [a for a in run.load("answers.json") if a["run"] < 2]))
run.save("match.json", out)
print("cost $%.2f" % run.cost["usd"])
for v in "ABCD":
    c = collections.Counter(m["match"] for m in out if m["version"] == v)
    print(
        v,
        dict(c),
        "questions fully matched:",
        len({m["n"] for m in out if m["version"] == v and m["match"] == "yes"}),
    )
