"""Only the known-solution check of run.py, for the current folder."""

import collections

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
        "of": run.match_digest(q, a["answer"]),
    }


def key(row):
    return row["n"], row["version"], row["run"], row.get("of")


jobs = {
    (a["n"], a["version"], a["run"], run.match_digest(questions[a["n"]], a["answer"])): a
    for a in run.load("answers.json")
    if a["run"] < 2
}
out = run.fill("match.json", jobs, key, one, 25)
print("cost $%.2f" % run.cost["usd"])
for v in "ABCD":
    c = collections.Counter(m["match"] for m in out if m["version"] == v)
    print(
        v,
        dict(c),
        "questions fully matched:",
        len({m["n"] for m in out if m["version"] == v and m["match"] == "yes"}),
    )
