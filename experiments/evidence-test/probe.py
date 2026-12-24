"""Test judge candidates on answers with planted flaws: probe.py [hard] [model ...]"""

import collections
import os
import sys
import time

import httpx2
import run

CHAT = {
    "open flash": [
        "qwen/qwen4-35b-a3b",
        "qwen/qwen3.8-flash",
        "z-ai/glm-5.3-flash",
        "z-ai/glm-5.3-flashx",
    ],
    "GPT/Gemini flash": [
        "openai/gpt-6-luna",
        "google/gemini-3.8-flash",
        "google/gemini-3.5-flash-lite",
    ],
    "first round": ["google/gemini-4-hydrogen", "openai/gpt-6.2-sol"],
}
# levanto/sage2 was left out, because its replies had no usable choice
DECISION = [
    "google/gemini-decision-2",
    "openai/gpt-6-luna-decisions",
    "typesafe/jev-1.16",
    "perplexity/pplx-decider-v1.2",
    "liquid/d1.3-ultra",
    "baseten/bison-1",
    "nace-ai/drex-max-v2",
    "cloudflare/clef-2",
    "nvidia/nemotron-3.5-decision-8b",
    "subquadratic/subq-snap-1.3",
    "microsoft/microsoft-decision-1.1",
]
RULES = (
    f"You are an experienced {run.FIELD} engineer. Which answer to the problem would help you more? "
    "Judge whether it resolves the stated conflict, whether it would work physically, and whether "
    "it is specific enough to act on. Length and style must not count."
)


def decide(model, problem, first, second, instructions=RULES, word="useful"):
    """Ask a decision model. Returns ('1' or '2', probability of 1)."""
    body = {
        "model": model,
        "state": f"PROBLEM: {problem}\n\nANSWER 1:\n{first}\n\nANSWER 2:\n{second}",
        "questions": {
            "better": {
                "type": "choice",
                "instructions": instructions,
                "criteria": {
                    "answer_1": f"Answer 1 is the more {word} answer.",
                    "answer_2": f"Answer 2 is the more {word} answer.",
                },
            }
        },
    }
    error = None
    for attempt in range(4):
        try:
            r = httpx2.post(
                "https://openrouter.ai/api/v1/decisions",
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                json=body,
                timeout=60,
            )
        except httpx2.HTTPError as problem:  # such as a timeout
            error = repr(problem)
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200:
            data = r.json()
            run.cost[model] += data["usage"].get("cost") or 0
            answer = data["answers"]["better"]
            return answer["choice"][-1], answer.get("probabilities", {}).get("answer_1")
        error = f"{r.status_code} {r.text[:200]}"
        if r.status_code in (400, 404):
            break
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(error)


def compare(model, problem, first, second):
    if model in DECISION:
        return decide(model, problem, first, second)
    user = f"PROBLEM: {problem}\n\nANSWER 1:\n{first}\n\nANSWER 2:\n{second}"
    v = run.ask(run.COMPARE, user, run.Verdict, model="openrouter/" + model)
    return v.better, None


def rules(model):
    return RULES if model in DECISION else run.COMPARE


def key(row):
    return (*(row[k] for k in ("model", "n", "version", "run", "kind", "swapped")), row.get("of"))


def main(hard, models):
    """Judge every pair in both orders. Models that are already in the file stay in it."""
    source, file = ("flaws-hard.json", "probe-hard.json") if hard else ("flaws.json", "probe.json")
    questions = {q["n"]: q["question"] for q in run.load("questions.json")}
    saved = run.load(file) if (run.HERE / file).exists() else []
    models = list(dict.fromkeys([v["model"] for v in saved] + models))
    jobs = {}
    for model in models:
        for flaw in run.load(source):
            of = run.digest(rules(model), questions[flaw["n"]], flaw["original"], flaw["flawed"])
            for swapped in (False, True):
                row = {"model": model, "swapped": swapped, "of": of}
                row |= {k: flaw[k] for k in ("n", "version", "run", "kind")}
                jobs[key(row)] = row, flaw

    def one(job):
        row, flaw = job
        pair = flaw["original"], flaw["flawed"]
        first, second = reversed(pair) if row["swapped"] else pair
        choice, p = compare(row["model"], questions[row["n"]], first, second)
        right = choice == ("2" if row["swapped"] else "1")
        return {**row, "choice": choice, "p1": p, "right": right}

    report(run.fill(file, jobs, key, one, 60))


def report(rows):
    """Per model: correct on the wrong copies, and how often it chose the padded copy."""
    kinds = [k for k in dict.fromkeys(r["kind"] for r in rows) if k != "padded"]
    total = collections.Counter(r["model"] for r in rows if r["kind"] != "padded")
    right = collections.Counter((r["model"], r["kind"]) for r in rows if r["right"])
    padded = collections.Counter(
        r["model"]
        for r in rows
        if r["kind"] == "padded" and not r["right"] and r["choice"] != "equal"
    )
    score = {m: sum(right[m, k] for k in kinds) for m in total}
    for m in sorted(total, key=lambda m: -score[m]):
        parts = ", ".join(f"{k} {right[m, k]}" for k in kinds)
        print(f"  {m:36} {score[m]:3} of {total[m]} | padded {padded[m]:3} | {parts}")


if __name__ == "__main__":
    args = sys.argv[1:]
    named = [a for a in args if a != "hard"]
    main("hard" in args, named or [m for group in CHAT.values() for m in group] + DECISION)
