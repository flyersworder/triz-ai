"""Test judge candidates on answers with planted flaws."""

import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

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
DECISION = [
    "google/gemini-decision-2",
    "openai/gpt-6-luna-decisions",
    "typesafe/jev-1.16",
    "perplexity/pplx-decider-v1.2",
    "liquid/d1.3-ultra",
    "baseten/bison-1",
    "nace-ai/drex-max-v2",
    "cloudflare/clef-2",
    "levanto/sage2",
    "nvidia/nemotron-3.5-decision-8b",
    "subquadratic/subq-snap-1.3",
    "microsoft/microsoft-decision-1.1",
]
RULES = (
    f"You are an experienced {run.FIELD} engineer. Which answer to the problem would help you more? "
    "Judge whether it resolves the stated conflict, whether it would work physically, and whether "
    "it is specific enough to act on. Length and style must not count."
)


def decide(model, problem, first, second):
    """Ask a decision model. Returns ('1' or '2', probability of 1)."""
    body = {
        "model": model,
        "state": f"PROBLEM: {problem}\n\nANSWER 1:\n{first}\n\nANSWER 2:\n{second}",
        "questions": {
            "better": {
                "type": "choice",
                "instructions": RULES,
                "criteria": {
                    "answer_1": "Answer 1 is the more useful answer.",
                    "answer_2": "Answer 2 is the more useful answer.",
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


def test(model):
    questions = {q["n"]: q["question"] for q in run.load("questions.json")}

    def one(job):
        row, swapped = job
        first, second = (
            (row["flawed"], row["original"]) if swapped else (row["original"], row["flawed"])
        )
        choice, p = compare(model, questions[row["n"]], first, second)
        return {
            "n": row["n"],
            "kind": row["kind"],
            "swapped": swapped,
            "choice": choice,
            "p1": p,
            "right": choice == ("2" if swapped else "1"),
        }

    start = time.time()
    try:
        with ThreadPoolExecutor(8) as pool:
            out = list(
                pool.map(one, [(r, s) for r in run.load("flaws.json") for s in (False, True)])
            )
    except Exception as error:
        return model, None, str(error)[:200]
    return model, out, round(time.time() - start)


if __name__ == "__main__":
    models = sys.argv[1:] or [m for group in CHAT.values() for m in group] + DECISION
    with ThreadPoolExecutor(len(models)) as pool:
        results = list(pool.map(test, models))
    saved = {}
    print(f"{'model':36} right/60  constraint physics vague  both-orders  picked-1  cost  s")
    for model, out, info in sorted(results, key=lambda r: -sum(x["right"] for x in r[1] or [])):
        if out is None:
            print(model, "FAILED", info)
            continue
        saved[model] = out
        kinds = collections.Counter(x["kind"] for x in out if x["right"])
        both = collections.Counter(x["n"] for x in out if x["right"])
        cost = run.cost[model] or run.cost["openrouter/" + model]
        print(
            f"{model:36} {sum(x['right'] for x in out):5}     {kinds['constraint']:6} {kinds['physics']:8} {kinds['vague']:6}"
            f" {sum(c == 2 for c in both.values()):9}/30 {sum(x['choice'] == '1' for x in out):8}  ${cost:.4f} {info}"
        )
    (run.HERE / "probe.json").write_text(json.dumps(saved, indent=1))
