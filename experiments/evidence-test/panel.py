"""Judge the answers without source mentions, with a panel of three judges. Judges only what is missing in panel.json."""

import collections
import json
import random
import re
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


class Cleaned(BaseModel):
    answer: str


def load(name):
    return json.loads((folder / name).read_text())


def clean_all(answers):
    path = folder / "answers-clean.json"
    done = {
        (a["n"], a["version"], a["run"]): a["answer"]
        for a in (load(path.name) if path.exists() else [])
    }
    client = LLMClient()

    def numbers(text):
        # Publication numbers must go, so they are not technical values
        return {x for x in re.findall(r"\d+(?:\.\d+)?", text) if len(x) < 6}

    def one(key):
        text, extra = answers[key], ""
        if not SOURCE.search(text):
            return text
        for _ in range(6):
            try:
                out = client._complete(
                    CLEAN + extra, text, Cleaned, max_tokens=8192
                ).answer.strip()
            except Exception:
                continue
            left = sorted({m.group(0) for m in SOURCE.finditer(out)})
            kept = len(numbers(out) & numbers(text)) / max(len(numbers(text)), 1)
            if not left and 0.75 < len(out) / len(text) < 1.05 and kept > 0.7:
                return out
            extra = (
                f" Your last copy still contained: {left}. Reword these places." if left else ""
            )
        return None

    todo = [k for k in answers if k not in done]
    with ThreadPoolExecutor(30) as pool:
        for key, text in zip(todo, pool.map(one, todo), strict=True):
            if text:
                done[key] = text
    rows = [{"n": n, "version": v, "run": r, "answer": t} for (n, v, r), t in sorted(done.items())]
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(
        "cleaned",
        len(done),
        "of",
        len(answers),
        "| missing",
        sorted(set(answers) - set(done)),
        flush=True,
    )
    return done


def judge(model, jobs, text, questions):
    def one(job):
        n, name, left, right, swapped = job
        first, second = (right, left) if swapped else (left, right)
        for attempt in range(3):
            try:
                choice, p = probe.compare(model, questions[n], text[n, *first], text[n, *second])
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
        won = "equal" if choice == "equal" else ("left" if (choice == "1") != swapped else "right")
        return {
            "model": model,
            "n": n,
            "pair": name,
            "run": left[1],
            "swapped": swapped,
            "won": won,
            "p1": p,
        }

    start = time.time()
    with ThreadPoolExecutor(60 if "qwen" in model else 30) as pool:
        out = list(pool.map(one, jobs))
    cost = run.cost[model] or run.cost["openrouter/" + model]
    print(f"{model}: {len(out)} judgements, ${cost:.2f}, {time.time() - start:.0f}s", flush=True)
    return out


def main():
    questions = {q["n"]: q["question"] for q in load("questions.json")}
    text = clean_all({(a["n"], a["version"], a["run"]): a["answer"] for a in load("answers.json")})
    jobs = []
    for n in questions:
        pairs = [((x, r), (y, r), f"{x}-{y}") for x, y in PAIRS for r in (0, 1)]
        pairs += [(("C", 0), ("C", 2), "noise"), (("C", 1), ("C", 3), "noise")]
        for left, right, name in pairs:
            if (n, *left) in text and (n, *right) in text:
                jobs += [(n, name, left, right, s) for s in (False, True)]
    random.Random(7).shuffle(jobs)
    old = load("panel.json") if (folder / "panel.json").exists() else []
    done = {(v["model"], v["n"], v["pair"], v["run"], v["swapped"]) for v in old}

    def missing(m):
        return judge(
            m, [j for j in jobs if (m, j[0], j[1], j[2][1], j[4]) not in done], text, questions
        )

    with ThreadPoolExecutor(3) as pool:
        out = old + [v for rows in pool.map(missing, PANEL) for v in rows]
    (folder / "panel.json").write_text(json.dumps(out, indent=1))
    report(out)


def report(out):
    from math import comb

    def sign(a, b):
        n = a + b
        return min(1.0, 2 * sum(comb(n, i) for i in range(max(a, b), n + 1)) / 2**n) if n else 1.0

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
        print(
            f"{name:6} PANEL left {major['left']} right {major['right']} tie {major['tie']} of {len(verdicts)}"
            f" p={sign(major['left'], major['right']):.4f} | " + " | ".join(line)
        )


if __name__ == "__main__":
    main()
