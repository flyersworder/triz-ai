"""Judge the answers without source mentions, with a panel of three judges. Judges only what is missing in panel.json."""

import collections
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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


def save(name, data):
    (folder / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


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
    """Clean what is not in answers-clean.json yet. Returns the texts and the answers that changed."""
    path = folder / "answers-clean.json"
    rows = {
        (a["n"], a["version"], a["run"]): a for a in (load(path.name) if path.exists() else [])
    }
    client = LLMClient()
    todo = [k for k in answers if not rows.get(k, {}).get("checked")]
    changed = set()
    failed = []

    def one(key):
        try:
            return clean(client, rows[key]["answer"] if key in rows else answers[key])
        except Exception as error:
            failed.append(f"{key}: {str(error)[:100]}")
            return False

    with ThreadPoolExecutor(14) as pool:
        for key, text in zip(todo, pool.map(one, todo), strict=True):
            if text is False:
                continue
            if text != rows.get(key, {}).get("answer"):
                changed.add(key)
            n, version, number = key
            # null: could not be cleaned, so it is left out and not tried again
            rows[key] = {
                "n": n,
                "version": version,
                "run": number,
                "answer": text,
                "checked": True,
            }
    save("answers-clean.json", [rows[k] for k in sorted(rows)])
    dropped = sorted(k for k, r in rows.items() if r["answer"] is None)
    print("cleaned", len(rows) - len(dropped), "| changed", len(changed), "| left out", dropped)
    return {k: r["answer"] for k, r in rows.items() if r["answer"]}, changed, failed


def sides(name, number):
    """The two answers behind a verdict."""
    if name == "noise":
        return ("C", number), ("C", number + 2)
    left, right = name.split("-")
    return (left, number), (right, number)


def judge(model, jobs, text, questions, keep):
    """Judge the jobs. Calls keep(verdict) for each one, so that a failed call loses nothing else."""

    def one(job):
        n, name, left, right, swapped = job
        first, second = (right, left) if swapped else (left, right)
        for attempt in range(3):
            try:
                choice, p = probe.compare(model, questions[n], text[n, *first], text[n, *second])
                break
            except Exception:
                if attempt == 2:
                    return None
                time.sleep(5)
        won = "equal" if choice == "equal" else ("left" if (choice == "1") != swapped else "right")
        verdict = {"model": model, "n": n, "pair": name, "run": left[1], "swapped": swapped}
        keep({**verdict, "won": won, "p1": p})
        return True

    start = time.time()
    with ThreadPoolExecutor(60 if "qwen" in model else 30) as pool:
        out = list(pool.map(one, jobs))
    cost = run.cost[model] or run.cost["openrouter/" + model]
    print(
        f"{model}: {out.count(True)} judgements, {out.count(None)} failed, ${cost:.2f},"
        f" {time.time() - start:.0f}s",
        flush=True,
    )
    return out.count(None)


def main():
    questions = {q["n"]: q["question"] for q in load("questions.json")}
    answers = {(a["n"], a["version"], a["run"]): a["answer"] for a in load("answers.json")}
    text, changed, failed = clean_all(answers)
    out = load("panel.json") if (folder / "panel.json").exists() else []
    # A verdict counts only for the texts that were judged
    out = [v for v in out if not {(v["n"], *s) for s in sides(v["pair"], v["run"])} & changed]
    save("panel.json", out)
    if failed:
        sys.exit(f"{len(failed)} answers could not be checked. Run this again. {failed[0]}")
    done = {(v["model"], v["n"], v["pair"], v["run"], v["swapped"]) for v in out}
    jobs = []
    for n in questions:
        for name in [f"{x}-{y}" for x, y in PAIRS] + ["noise"]:
            for number in (0, 1):
                left, right = sides(name, number)
                if (n, *left) in text and (n, *right) in text:
                    jobs += [(n, name, left, right, s) for s in (False, True)]
    random.Random(7).shuffle(jobs)
    lock = threading.Lock()

    def keep(verdict):
        with lock:
            out.append(verdict)
            save("panel.json", out)

    def missing(m):
        todo = [j for j in jobs if (m, j[0], j[1], j[2][1], j[4]) not in done]
        return judge(m, todo, text, questions, keep)

    with ThreadPoolExecutor(3) as pool:
        failed = sum(pool.map(missing, PANEL))
    order = {m: i for i, m in enumerate(PANEL)}
    out.sort(key=lambda v: (order[v["model"]], v["n"], v["pair"], v["run"], v["swapped"]))
    save("panel.json", out)
    if failed:
        sys.exit(f"{failed} judgements failed. Run this again to add them.")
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
