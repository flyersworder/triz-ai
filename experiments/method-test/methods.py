"""TRIZ, --deep or a stronger model: write, rewrite and judge the answers of one field. See plan.md.

Usage: uv run python methods.py battery|power [number of questions]
Resumes where it stopped. report.py prints the results of both fields.
"""

import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
EARLIER = HERE.parent / "evidence-test"
FOLDER = sys.argv[1]
# A run with fewer questions has its own folder, or it would drop the results of the others
OUT = f"{FOLDER}-first-{sys.argv[2]}" if sys.argv[2:] and sys.argv[2].isdigit() else FOLDER
(HERE / OUT).mkdir(exist_ok=True)
os.environ["EVIDENCE_FIELD"] = {"battery": "battery", "power": "power electronics"}[FOLDER]
os.environ["EVIDENCE_FOLDER"] = f"../method-test/{OUT}"  # decides where files are and the field
sys.path.insert(0, str(EARLIER))

import json  # noqa: E402

import litellm  # noqa: E402
import probe  # noqa: E402
import run  # noqa: E402
from panel import PANEL  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from triz_ai.knowledge.contradictions import common_principles, lookup  # noqa: E402
from triz_ai.llm.client import LLMClient  # noqa: E402

LIMIT = 5.0  # dollars per field, over all rounds
STRONG = "openrouter/anthropic/claude-sonnet-5.6"
WRITER = "openrouter/google/gemini-3.8-flash"
PLAIN = (
    "You are an expert engineer. Given a technical problem, generate 3 concrete solution "
    "directions that resolve it and are actionable and specific (not generic advice). For each, "
    "give a short title and 2-3 sentences explaining the approach."
)
FORM = (
    "Rewrite the engineering answer in a fixed form. Keep the same directions in the same order, "
    "each as 'number. title: text' with a text of at most 90 words, and an empty line between "
    "them. If a text is longer, shorten it to 80 to 90 words, and keep its core mechanism and its "
    "most important details and values. If it is not longer, copy it word for word and never "
    "lengthen it. Shorten titles to at most 12 words. Never add a fact, value or idea, and never "
    "correct or improve the content. Remove every mention of TRIZ, ARIZ, inventive principles and "
    "their names or numbers, contradictions, ideality, the ideal final result, analysis methods, "
    "patents, papers and companies, and state the technical idea directly instead."
)
REVEALS = re.compile(
    r"\bTRIZ|\bARIZ|\binventive|\bprinciples? (?:of|\d)|ideal final|\bideality|\bIFR\b"
    r"|su-field|\bpatent|contradiction",
    re.I,
)
NOVELTY = (
    f"You are an experienced {run.FIELD} engineer. Which answer to the problem is more novel? An "
    "idea is novel if most experienced engineers would not think of it first and it could still "
    "work physically. Ideas that cannot work, and unusual words for a common idea, are not novel. "
    "Length, style, detail and practicality must not count."
)
# Left and right answer, whether the original texts are compared, and what is judged
PAIRS = {
    "N-P": ("N", "P", False, "useful"),
    "D-N": ("D", "N", False, "useful"),
    "S-N": ("S", "N", False, "useful"),
    "noise": ("N", "N2", False, "useful"),
    "D-N original": ("D", "N", True, "useful"),
    # Added after the first results, see plan.md
    "F-P": ("F", "P", False, "useful"),
    "F-N": ("F", "N", False, "useful"),
    "S-Q": ("S", "Q", False, "useful"),
    # Second round, with the right matrix
    "M-P": ("M", "P", False, "useful"),
    "M-N": ("M", "N", False, "useful"),
    "M-P novelty": ("M", "P", False, "novel"),
    "noise novelty": ("N", "N2", False, "novel"),
}
MATCHER = "openrouter/openai/gpt-6-luna"  # compares answers with the patents' solutions

lock = threading.Lock()
ledger = HERE / OUT / "cost.json"
spent = json.loads(ledger.read_text()) if ledger.exists() else {}
complete = litellm.completion


def metered(**kwargs):
    """Count the cost of every call, over all runs, and stop at the limit."""
    if sum(spent.values()) > LIMIT:
        raise RuntimeError(f"the limit of ${LIMIT} is reached")
    response = complete(**kwargs)
    with lock:
        model = kwargs["model"]
        spent[model] = spent.get(model, 0) + (getattr(response.usage, "cost", 0) or 0)
        ledger.write_text(json.dumps(spent, indent=1) + "\n")
    return response


litellm.completion = metered


class Direction(BaseModel):
    title: str
    description: str


class Directions(BaseModel):
    directions: list[Direction]


class Rewritten(BaseModel):
    answer: str


def as_text(directions):
    return "\n\n".join(f"{i}. {d.title}: {d.description}" for i, d in enumerate(directions, 1))


def parts(text):
    return re.split(r"\n\n(?=\d\. )", text.strip())


def right_principles(evidence):
    """What analyze recommends for the same contradiction since the matrix was corrected."""
    pair = evidence["improving"], evidence["worsening"]
    return lookup(*pair) or common_principles(*pair)


def write(version, question, evidence):
    """The directions of one new answer."""
    if version == "D":
        from triz_ai.engine.ariz import orchestrate_deep  # needs triz-ai 0.23.0 or earlier

        solutions = orchestrate_deep(
            question, LLMClient(), None
        ).verification.synthesized_solutions
        return sorted(solutions, key=lambda s: -s.ideality_score)[:3]
    if version == "M":
        evidence = {**evidence, "principles": right_principles(evidence)}
    if version in "PQ":
        client = LLMClient(model=STRONG) if version == "Q" else LLMClient()
        return client._complete(PLAIN, f"Problem: {question}", Directions).directions
    principles = [run.PRINCIPLES[p] for p in evidence["principles"]]
    client = LLMClient(model=STRONG) if version == "S" else LLMClient()
    batch = client.generate_solution_directions(
        question,
        run.PARAMS[evidence["improving"]],
        run.PARAMS[evidence["worsening"]],
        [{"name": p.name, "description": p.description} for p in principles],
        [],
    )
    return batch.directions


def answers(questions, evidence):
    def one(job):
        n, version, of = job
        for attempt in range(4):
            start = time.time()
            try:
                directions = write(version, questions[n], evidence[n])
                # The saved answers of N were made with the same check
                if len(directions) < 3 or any(len(d.description) < 100 for d in directions):
                    raise ValueError(f"incomplete answer, {len(directions)} directions")
                row = {"n": n, "version": version, "answer": as_text(directions), "of": of}
                return {**row, "seconds": round(time.time() - start)}
            except Exception as error:
                print("retry", n, version, str(error)[:120], flush=True)
                if attempt == 3:
                    raise
                time.sleep(4 * (attempt + 1))

    jobs = {
        (n, v, run.digest(v, questions[n])): (n, v, run.digest(v, questions[n]))
        for v in "PSDFQM"
        for n in questions
    }
    rows = run.fill("answers.json", jobs, lambda a: (a["n"], a["version"], a["of"]), one, 12)
    text = {(a["n"], a["version"]): a["answer"] for a in rows}
    for a in json.loads((EARLIER / FOLDER / "answers.json").read_text()):
        if a["version"] == "A" and a["n"] in questions:
            text[a["n"], "N" if a["run"] == 0 else "N2"] = a["answer"]
    return text


def same_form(text, file="answers-form.json"):
    """Rewrite all answers to the same length, without terms that reveal the version."""

    def one(job):
        n, version, of = job
        original, extra = text[n, version], ""
        for _ in range(6):
            new = run.ask(FORM + extra, original, Rewritten, model=WRITER).answer.strip()
            words = [len(p.split()) for p in parts(new)]
            found = sorted({m.group(0) for m in REVEALS.finditer(new)})
            if len(words) == len(parts(original)) and max(words) <= 108 and not found:
                return {"n": n, "version": version, "answer": new, "of": of}
            extra = f" The last attempt had texts of {words} words and still mentioned {found}."
        raise RuntimeError(f"no usable rewrite: {words} {found}")

    jobs = {(*k, run.digest(FORM, t)): (*k, run.digest(FORM, t)) for k, t in text.items()}
    rows = run.fill(file, jobs, lambda a: (a["n"], a["version"], a["of"]), one, 16)
    return {(a["n"], a["version"]): a["answer"] for a in rows}


def more_novel(model, question, first, second):
    if model in probe.DECISION:
        return probe.decide(model, question, first, second, NOVELTY, "novel")[0]
    user = f"PROBLEM: {question}\n\nANSWER 1:\n{first}\n\nANSWER 2:\n{second}"
    rules = NOVELTY + " Say 'equal' only if you cannot tell them apart. Reason in one sentence."
    return run.ask(rules, user, run.Verdict, model="openrouter/" + model).better


def judge(questions, original, form, pairs=PAIRS, file="panel.json"):
    jobs = {}
    for model in PANEL:
        for n in questions:
            for pair, (left, right, raw, aspect) in pairs.items():
                text = original if raw else form
                sides = text[n, left], text[n, right]
                rules = probe.rules(model) if aspect == "useful" else NOVELTY
                of = run.digest(rules, questions[n], *sides)
                for swapped in (False, True):
                    jobs[model, n, pair, swapped, of] = (model, n, pair, swapped, of, sides)

    def one(job):
        model, n, pair, swapped, of, sides = job
        first, second = reversed(sides) if swapped else sides
        if pairs[pair][3] == "useful":
            choice, _ = probe.compare(model, questions[n], first, second)
        else:
            choice = more_novel(model, questions[n], first, second)
        won = "equal" if choice == "equal" else ("left" if (choice == "1") != swapped else "right")
        return {"model": model, "n": n, "pair": pair, "swapped": swapped, "won": won, "of": of}

    def key(v):
        return v["model"], v["n"], v["pair"], v["swapped"], v["of"]

    return run.fill(file, jobs, key, one, 40)


def known(rows, form):
    """Does an answer contain the solution of the patent behind the question?"""
    questions = {q["n"]: q for q in rows}

    def one(job):
        n, version, of = job
        q = questions[n]
        user = f"PROBLEM: {q['question']}\n\nKNOWN SOLUTION: {q['solution']}\n\n"
        m = run.ask(run.MATCH, user + f"ANSWER:\n{form[n, version]}", run.Match, model=MATCHER)
        return {"n": n, "version": version, "match": m.match, "reason": m.reason, "of": of}

    jobs = {}
    for (n, version), text in form.items():
        job = n, version, run.match_digest(questions[n], text)
        jobs[job] = job
    run.fill("match.json", jobs, lambda m: (m["n"], m["version"], m["of"]), one, 20)


def main():
    count = int(sys.argv[2]) if len(sys.argv) > 2 else None
    rows = json.loads((EARLIER / FOLDER / "questions.json").read_text())[:count]
    questions = {q["n"]: q["question"] for q in rows}
    evidence = {e["n"]: e for e in json.loads((EARLIER / FOLDER / "evidence.json").read_text())}
    original = answers(questions, evidence)
    print("answers done", {k: round(v, 3) for k, v in spent.items()}, flush=True)
    form = same_form(original)
    print("rewriting done", flush=True)
    judge(questions, original, form)
    known(rows, form)
    print("judging done", {k: round(v, 3) for k, v in spent.items()}, flush=True)


if __name__ == "__main__":
    main()
