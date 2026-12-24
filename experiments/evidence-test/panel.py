"""Judge the answers without source mentions, with a panel of three judges. Judges only what is missing in panel.json, or whose texts have changed."""

import collections
import json
import re
import time

import probe
import run
from pydantic import BaseModel

from triz_ai.llm.client import LLMClient

PANEL = ["qwen/qwen3.8-flash", "google/gemini-decision-2", "openai/gpt-6-luna"]
PAIRS = [("B", "C"), ("D", "C"), ("A", "B"), ("A", "C"), ("A", "D")]
SOURCE = re.compile(
    r"\bpatent|web search|\bUS ?\d{7,}|et al|\bstud(y|ies)\b|\bpaper\b|literature|reported", re.I
)
CLEAN = (
    "Copy the engineering answer, but remove every mention of where an idea comes from: patents, "
    "papers, studies, authors, companies, product names, publication numbers and phrases such as "
    "'as reported' or 'similar to the cited work'. Keep every technical detail, number, title and "
    "the numbering exactly as they are. Do not add, shorten or improve anything else."
)
folder = run.HERE


FINDER = "openrouter/google/gemini-3.8-flash"
FIND = """List every phrase in the engineering answer that shows its author was looking at external sources: a named company, product, part number, author, publication, standard document, website, patent or reference design; or wording such as 'the cited work', 'as reported', 'published designs', 'similar to the approach in', 'the prior example', 'the evidence'. Copy each phrase VERBATIM (3 to 12 words). Generic technology names (GaN, MOSFET, Kapton, Nomex, PEEK, CAN, LLC), physical laws and TRIZ principle names are not sources. Empty list if there are none."""


class Mentions(BaseModel):
    phrases: list[str]


class Cleaned(BaseModel):
    answer: str


def load(name):
    return json.loads((folder / name).read_text())


def numbers(text):
    # Publication and part numbers must go, so they are not technical values
    return {x for x in re.findall(r"(?<![A-Za-z\d-])\d+(?:\.\d+)?", text) if len(x) < 5}


def mentions(text):
    """Phrases that reveal a source: found by the keyword filter or by a model."""
    found = run.ask(FIND, text, Mentions, model=FINDER).phrases
    return sorted(
        {m.group(0) for m in SOURCE.finditer(text)}
        | {p for p in found if p.strip() and p.lower() in text.lower()}
    )


def clean(client, text):
    """Reword the text until it has no source mention. None if that does not work in 8 attempts.

    Raises an error if the models cannot be reached, because that says nothing about the text.
    """
    current = text
    errors = attempts = 0
    while attempts < 8:
        try:
            left = mentions(current)
            if not left:
                return current
            extra = f" Reword at least these places, so that they state the idea directly: {left}"
            out = client._complete(CLEAN + extra, current, Cleaned, max_tokens=8192).answer.strip()
        except Exception as error:
            errors += 1
            if errors == 6:
                raise
            print("retry clean", str(error)[:80], flush=True)
            time.sleep(5 * errors)
            continue
        attempts += 1
        kept = len(numbers(out) & numbers(text)) / max(len(numbers(text)), 1)
        if 0.75 < len(out) / len(text) < 1.05 and kept > 0.7:
            current = out
    return None


def clean_all(answers):
    """Clean every answer that is not in answers-clean.json yet, or whose text has changed."""
    client = LLMClient()

    def one(key):
        n, version, number, of = key
        # null: could not be cleaned, so it is left out and not tried again
        text = clean(client, answers[n, version, number])
        return {"n": n, "version": version, "run": number, "answer": text, "of": of}

    jobs = {(*k, run.digest(t)): (*k, run.digest(t)) for k, t in sorted(answers.items())}
    rows = run.fill(
        "answers-clean.json",
        jobs,
        lambda a: (a["n"], a["version"], a["run"], a.get("of")),
        one,
        14,
    )
    dropped = [(a["n"], a["version"], a["run"]) for a in rows if a["answer"] is None]
    print("cleaned", len(rows) - len(dropped), "| left out", dropped, flush=True)
    return {(a["n"], a["version"], a["run"]): a["answer"] for a in rows if a["answer"]}


def sides(name, number):
    """The two answers behind a verdict."""
    if name == "noise":
        return ("C", number), ("C", number + 2)
    left, right = name.split("-")
    return (left, number), (right, number)


def main():
    questions = {q["n"]: q["question"] for q in load("questions.json")}
    text = clean_all({(a["n"], a["version"], a["run"]): a["answer"] for a in load("answers.json")})
    jobs = {}
    for model in PANEL:
        for n in questions:
            for name in [f"{x}-{y}" for x, y in PAIRS] + ["noise"]:
                for number in (0, 1):
                    left, right = sides(name, number)
                    if (n, *left) in text and (n, *right) in text:
                        rules = probe.rules(model)
                        of = run.digest(rules, questions[n], text[n, *left], text[n, *right])
                        for swapped in (False, True):
                            key = (model, n, name, number, swapped, of)
                            jobs[key] = key

    def one(key):
        model, n, name, number, swapped, of = key
        left, right = sides(name, number)
        first, second = (right, left) if swapped else (left, right)
        choice, p = probe.compare(model, questions[n], text[n, *first], text[n, *second])
        won = "equal" if choice == "equal" else ("left" if (choice == "1") != swapped else "right")
        verdict = {"model": model, "n": n, "pair": name, "run": number, "swapped": swapped}
        return {**verdict, "won": won, "p1": p, "of": of}

    def key(v):
        return v["model"], v["n"], v["pair"], v["run"], v["swapped"], v.get("of")

    start = time.time()
    out = run.fill("panel.json", jobs, key, one, 60)
    print(f"cost ${sum(run.cost[m] + run.cost['openrouter/' + m] for m in PANEL):.2f},", end=" ")
    print(f"{time.time() - start:.0f}s")
    report(out)


def report(out):
    from math import comb

    def sign(a, b):
        n = a + b
        return min(1.0, 2 * sum(comb(n, i) for i in range(max(a, b), n + 1)) / 2**n) if n else 1.0

    totals = {}
    for name in [f"{x}-{y}" for x, y in PAIRS] + ["noise"]:
        verdicts = collections.defaultdict(list)
        line = []
        for model in PANEL:
            votes = collections.defaultdict(collections.Counter)
            for v in out:
                if v["pair"] == name and v["model"] == model:
                    votes[v["n"]][v["won"]] += 1
            won = {
                n: "left"
                if c["left"] > c["right"]
                else "right"
                if c["right"] > c["left"]
                else "tie"
                for n, c in votes.items()
            }
            for n, w in won.items():
                verdicts[n].append(w)
            c = collections.Counter(won.values())
            line.append(
                f"{model.split('/')[1]} {c['left']}-{c['right']}-{c['tie']} (p={sign(c['left'], c['right']):.3f})"
            )
        major = collections.Counter(
            next((s for s in ("left", "right") if w.count(s) >= 2), "tie")
            for w in verdicts.values()
        )
        totals[name] = major["left"], major["right"]
        print(
            f"{name:6} PANEL left {major['left']} right {major['right']} tie {major['tie']} of {len(verdicts)}"
            f" p={sign(major['left'], major['right']):.4f} | " + " | ".join(line)
        )
    return totals


if __name__ == "__main__":
    main()
