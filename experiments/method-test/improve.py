"""Third round: can the ideas of TRIZ be made workable? See plan.md.

Usage: uv run python improve.py battery|power choice|test [W|B|V]
"""

import json
import sys

import methods
import run
from pydantic import BaseModel

from triz_ai.llm.client import LLMClient

FIELD, STEP = sys.argv[1:3]
methods.LIMIT = {"battery": 3.6, "power": 4.75}[FIELD]  # about $1 per field for this round
CHECK = (
    "You are an expert engineer who turns inventive ideas into solutions that work. Below are a "
    "technical problem and several ideas for it. Check for each idea whether its central mechanism "
    "is physically sound, whether it really resolves the conflict in the problem, and whether it "
    "can be built with available materials and processes.\n"
    "- Keep the inventive core of an idea, but repair what would not work and remove parts that it "
    "does not need.\n"
    "- If an idea cannot be repaired, replace it with another unusual one that works.\n"
    "- Be specific: name the mechanism and the most important materials, dimensions or values.\n"
    "Return exactly 3 solution directions. For each, give a short title and 2-3 sentences "
    "explaining the approach. Do not write about the check itself."
)
# The revision, see plan.md
SIMPLE = (
    "You are an experienced engineer who turns inventive ideas into solutions that a team would "
    "really build. Below are a technical problem and several ideas for it. For each idea, find its "
    "inventive core: the one unusual principle that resolves the conflict. Then design the simplest "
    "solution that uses this core.\n"
    "- Prefer proven components, materials and processes. Add as few parts as possible, or let an "
    "existing part do the job.\n"
    "- Check that it works physically, resolves the conflict, and creates no worse problem, such "
    "as a safety risk or a new failure. If that is not possible, replace the idea with another "
    "unusual one that is simple and works.\n"
    "- Explain the mechanism clearly. Give a number only if it follows from the problem or is "
    "common practice. Never invent precise values.\n"
    "- Say how the design handles its main risk.\n"
    "Return exactly 3 solution directions. For each, give a short title and 2-3 sentences "
    "explaining the approach. Do not write about the check itself."
)
BOTH = (
    "You are an expert engineer who also knows TRIZ. Given a technical problem, its contradiction "
    "and TRIZ principles, generate exactly 3 concrete solution directions that are actionable and "
    "specific (not generic advice).\n"
    "- practical: 2 solutions that an experienced engineer would recommend. Ignore the TRIZ "
    "principles for these.\n"
    "- inventive: 1 solution that most engineers would not think of first. Use the principles as "
    "hints, and ignore those that do not fit. It must work physically and be possible to build.\n"
    "For each, give a short title and 2-3 sentences explaining the approach."
)


PROMPTS = {"W": CHECK, "B": BOTH, "V": SIMPLE}


class Both(BaseModel):
    practical: list[methods.Direction]
    inventive: list[methods.Direction]


def load(name):
    return json.loads((methods.HERE / FIELD / name).read_text())


def write(version, question, evidence, ideas):
    client = LLMClient()
    if version != "B":
        user = f"Problem: {question}\n\nIdeas:\n{ideas}"
        return client._complete(PROMPTS[version], user, methods.Directions).directions
    principles = [run.PRINCIPLES[p] for p in methods.right_principles(evidence)]
    listed = "\n".join(f"- {p.name}: {p.description}" for p in principles)
    pair = run.PARAMS[evidence["improving"]], run.PARAMS[evidence["worsening"]]
    user = (
        f"Problem: {question}\n\nContradiction: Improving '{pair[0]}' worsens '{pair[1]}'\n\n"
        f"TRIZ principles:\n{listed}"
    )
    both = client._complete(BOTH, user, Both)
    return both.practical[:2] + both.inventive[:1]


def main():
    odd = STEP == "choice"
    rows = json.loads((methods.EARLIER / FIELD / "questions.json").read_text())
    questions = {q["n"]: q["question"] for q in rows if q["n"] % 2 == odd}
    evidence = {
        e["n"]: e for e in json.loads((methods.EARLIER / FIELD / "evidence.json").read_text())
    }
    first = {(a["n"], a["version"]): a["answer"] for a in load("answers.json")}
    form = {(a["n"], a["version"]): a["answer"] for a in load("answers-form.json")}
    versions = "WBV" if odd else sys.argv[3]

    def one(job):
        n, version, of = job
        for attempt in range(4):
            directions = write(version, questions[n], evidence[n], first[n, "M"])
            if len(directions) == 3 and all(len(d.description) >= 100 for d in directions):
                answer = methods.as_text(directions)
                return {"n": n, "version": version, "answer": answer, "of": of}
            print("incomplete", n, version, attempt, flush=True)
        raise RuntimeError(f"no complete answer for {n} {version}")

    jobs = {}
    for v in versions:
        for n in questions:
            of = run.digest(PROMPTS[v], questions[n], first[n, "M"])
            jobs[n, v, of] = (n, v, of)
    new = run.fill(
        f"{STEP}-answers.json", jobs, lambda a: (a["n"], a["version"], a["of"]), one, 15
    )
    original = {(a["n"], a["version"]): a["answer"] for a in new}
    print("answers done", flush=True)
    form |= methods.same_form(original, f"{STEP}-form.json")
    print("rewriting done", flush=True)
    pairs = {}
    for v in versions:
        pairs[f"{v}-P"] = (v, "P", False, "useful")
        pairs[f"{v}-P novelty"] = (v, "P", False, "novel")
        if not odd:
            pairs[f"{v}-M"] = (v, "M", False, "useful")
    methods.judge(questions, original, form, pairs, f"{STEP}-panel.json")
    print("judging done", round(sum(methods.spent.values()), 2), flush=True)


if __name__ == "__main__":
    main()
