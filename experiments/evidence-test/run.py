"""Patents or web search: write the answers and judge them blind. See plan.md.

Usage: uv run python run.py evidence|answers|judge. README.md explains all steps.
"""

import collections
import hashlib
import json
import logging
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).parent
load_dotenv(ROOT.parent.parent / ".env")
HERE = ROOT / os.environ.get("EVIDENCE_FOLDER", "battery")  # or "power"
FIELD = {"battery": "battery", "power": "power electronics"}.get(HERE.name) or os.environ.get(
    "EVIDENCE_FIELD"
)
if not FIELD:
    sys.exit("Set EVIDENCE_FIELD, which the judges are told, for example 'power electronics'.")

import litellm  # noqa: E402

from triz_ai.engine import analyzer  # noqa: E402
from triz_ai.engine.analyzer import search_patents  # noqa: E402
from triz_ai.knowledge.contradictions import lookup  # noqa: E402
from triz_ai.knowledge.parameters import load_parameters  # noqa: E402
from triz_ai.knowledge.principles import load_principles  # noqa: E402
from triz_ai.llm.client import LLMClient  # noqa: E402
from triz_ai.patents.store import PatentStore  # noqa: E402

JUDGE = "openrouter/google/gemini-4-hydrogen"
ITEMS, CHARS = 4, 700
PAIRS = [("B", "C"), ("D", "C"), ("A", "B"), ("A", "C"), ("A", "D")]
PARAMS = {p.id: p.name for p in load_parameters()}
PRINCIPLES = {p.id: p for p in load_principles()}


def load(name):
    return json.loads((HERE / name).read_text())


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def digest(*texts):
    """Ties a saved result to the texts it is about. Saved as "of" in each row."""
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()[:12]


def fill(name, jobs, key, work, threads):
    """Run work(job) for each job that has no row in the file yet, and save each row as it arrives.

    jobs maps the key of a row to its job. Keys include the digest, so a row about a text that has
    changed is dropped and made again. If some fail, the others are kept and the script stops.
    """
    rows = load(name) if (HERE / name).exists() else []
    rows = [r for r in rows if key(r) in jobs]
    done = {key(r) for r in rows}
    lock = threading.Lock()

    def one(job):
        try:
            row = work(job)
        except Exception as error:
            return str(error)[:200]
        with lock:
            rows.append(row)
            save(name, rows)

    with ThreadPoolExecutor(threads) as pool:
        failed = [e for e in pool.map(one, [j for k, j in jobs.items() if k not in done]) if e]
    order = {k: i for i, k in enumerate(jobs)}
    rows.sort(key=lambda r: order[key(r)])
    save(name, rows)
    if failed:
        sys.exit(f"{len(failed)} failed, the rest is saved in {name}. Run it again. {failed[0]}")
    return rows


def clip(item, source):
    text = " ".join((item.get("abstract") or "").split())[:CHARS]
    return {
        "title": item["title"],
        "abstract": text,
        "source": source,
        "id": item.get("id") or item.get("url"),
    }


def principles_for(web):
    if web["principles"]:
        return web["principles"]
    # Both matrix cells are empty: the principles this parameter's row uses most
    row = collections.Counter(p for w in range(1, 40) for p in lookup(web["improving"], w))
    return [p for p, _ in row.most_common(4)]


def evidence():
    client, store = LLMClient(), PatentStore(db_path=HERE / "patents.db")
    store.init_db()  # without this, searches return nothing
    assert store.search_patents(client.get_embedding("battery"), limit=1)
    # triz-ai only logs a failed search, which would look like "no patent is close enough"
    problems = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: problems.append(record.getMessage())
    analyzer.logger.addHandler(handler)

    def one(pair):
        q, web = pair
        ids = principles_for(web)
        found = search_patents(
            q["question"], client, store, ids, web["improving"], web["worsening"]
        )
        return {
            "n": q["n"],
            "improving": web["improving"],
            "worsening": web["worsening"],
            "principles": ids,
            "patents": [clip(p, "Patent") for p in found],
            "web": [clip(w, "Web search") for w in web["web"]],
        }

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, zip(load("questions.json"), load("web.json"), strict=True)))
    if problems:
        sys.exit(f"Nothing saved, because {len(problems)} patent searches failed: {problems[0]}")
    save("evidence-full.json", rows)
    publish(rows)


def publish(rows):
    """Write evidence.json: web pages as link, length and checksum, because the texts are not ours."""

    def web(item):
        text = item["abstract"]
        digest = hashlib.sha256(text.encode()).hexdigest()
        return {"title": item["title"], "url": item["id"], "chars": len(text), "sha256": digest}

    save("evidence.json", [{**e, "web": [web(w) for w in e["web"]]} for e in rows])


def items_for(version, e):
    k = min(ITEMS, len(e["web"]))
    if e["patents"]:
        k = min(k, len(e["patents"]))
    half = min((k + 1) // 2, len(e["patents"]))
    return {
        "A": [],
        "B": e["patents"][:k],
        "C": e["web"][:k],
        "D": e["patents"][:half] + e["web"][: k - half],
    }[version]


def answer_digest(question, version, e):
    return digest(question, e["improving"], e["worsening"], e["principles"], items_for(version, e))


def match_digest(q, answer):
    return digest(MATCH, q["question"], q["solution"], answer)


def answers():
    client = LLMClient()
    questions = {q["n"]: q for q in load("questions.json")}

    def one(job):
        e, version, run = job
        for attempt in range(4):
            try:
                batch = client.generate_solution_directions(
                    questions[e["n"]]["question"],
                    PARAMS[e["improving"]],
                    PARAMS[e["worsening"]],
                    [
                        {"name": PRINCIPLES[p].name, "description": PRINCIPLES[p].description}
                        for p in e["principles"]
                    ],
                    [dict(i) for i in items_for(version, e)],
                )
                # Once in 600 answers, the model wrote only a title and "..."
                if len(batch.directions) < 3 or any(
                    len(d.description) < 100 for d in batch.directions
                ):
                    raise ValueError("incomplete answer")
                text = "\n\n".join(
                    f"{i}. {d.title}: {d.description}" for i, d in enumerate(batch.directions, 1)
                )
                of = answer_digest(questions[e["n"]]["question"], version, e)
                return {"n": e["n"], "version": version, "run": run, "answer": text, "of": of}
            except Exception as error:
                print("retry", e["n"], version, str(error)[:100], flush=True)
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"no answer for question {e['n']} version {version}")

    # C is written four times: twice for the test and twice more for the noise check
    jobs = {
        (e["n"], v, r, answer_digest(questions[e["n"]]["question"], v, e)): (e, v, r)
        for e in load("evidence-full.json")
        for v in "ABCD"
        for r in range(4 if v == "C" else 2)
    }
    fill("answers.json", jobs, lambda a: (a["n"], a["version"], a["run"], a.get("of")), one, 25)


class Verdict(BaseModel):
    reason: str
    better: Literal["1", "2", "equal"]


class Match(BaseModel):
    reason: str
    match: Literal["yes", "partly", "no"]


COMPARE = (
    f"You are an experienced {FIELD} engineer. Two answers to the same problem were written by "
    "the same tool. Pick the one that would help you more. Judge whether it resolves the stated "
    "conflict, whether it would work physically, and whether it is specific enough to act on. "
    "Length, style and mentions of patents, papers or companies must not count for or against an "
    "answer. Say 'equal' only if you cannot tell them apart in usefulness. Reason in at most two "
    "sentences."
)
MATCH = (
    "You compare an answer with a known solution to the same problem. yes: one of its directions "
    "contains the core idea of the known solution, even in other words. partly: it has an "
    "important part of that idea, but not all of it. no: otherwise. Reason in one sentence."
)
cost = collections.Counter()


def ask(system, user, schema, model=None):
    from triz_ai.llm.client import _strictify_schema

    for attempt in range(4):
        try:
            r = litellm.completion(
                model=model or JUDGE,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": _strictify_schema(schema.model_json_schema()),
                        "strict": True,
                    },
                },
                reasoning_effort="low",
                max_completion_tokens=6000,
                timeout=90,
            )
            cost["usd"] += getattr(r.usage, "cost", 0) or 0
            cost[model or JUDGE] += getattr(r.usage, "cost", 0) or 0
            cost["calls"] += 1
            return schema.model_validate_json(r.choices[0].message.content)
        except Exception as error:
            if attempt == 3:
                raise
            print("retry judge", str(error)[:100], flush=True)
            time.sleep(3 * (attempt + 1))


def judge(rows, name):
    """Judge all pairs and compare all answers with the known solutions. Saves to the file."""
    questions = {q["n"]: q for q in load("questions.json")}
    text = {(a["n"], a["version"], a["run"]): a["answer"] for a in rows}
    jobs = []
    for n in sorted({a["n"] for a in rows}):
        pairs = [((x, r), (y, r), f"{x}-{y}") for x, y in PAIRS for r in (0, 1)]
        pairs += [(("C", 0), ("C", 2), "noise"), (("C", 1), ("C", 3), "noise")]
        for left, right, label in pairs:
            if (n, *left) in text and (n, *right) in text:
                jobs += [
                    ("pair", n, label, left, right, False),
                    ("pair", n, label, left, right, True),
                ]
        jobs += [("match", *key) for key in text if key[0] == n and key[2] < 2]
    random.Random(7).shuffle(jobs)

    def of(job):
        q = questions[job[1]]
        if job[0] == "match":
            return match_digest(q, text[job[1:]])
        return digest(COMPARE, q["question"], text[job[1], *job[3]], text[job[1], *job[4]])

    def one(job):
        if job[0] == "match":
            _, n, version, run = job
            q = questions[n]
            user = f"PROBLEM: {q['question']}\n\nKNOWN SOLUTION: {q['solution']}\n\nANSWER:\n{text[n, version, run]}"
            m = ask(MATCH, user, Match)
            return {
                "kind": "match",
                "n": n,
                "version": version,
                "run": run,
                "match": m.match,
                "reason": m.reason,
                "of": of(job),
            }
        _, n, label, left, right, swapped = job
        first, second = (right, left) if swapped else (left, right)
        user = (
            f"PROBLEM: {questions[n]['question']}\n\nANSWER 1:\n{text[n, *first]}\n\n"
            f"ANSWER 2:\n{text[n, *second]}"
        )
        v = ask(COMPARE, user, Verdict)
        won = (
            "equal"
            if v.better == "equal"
            else ("left" if (v.better == "1") != swapped else "right")
        )
        return {
            "kind": "pair",
            "n": n,
            "pair": label,
            "run": left[1],
            "swapped": swapped,
            "won": won,
            "reason": v.reason,
            "of": of(job),
        }

    def key(v):
        if v["kind"] == "match":
            return v["kind"], v["n"], v["version"], v["run"], v.get("of")
        return v["kind"], v["n"], v["pair"], v["run"], v["swapped"], v.get("of")

    def job_key(j):
        return (*(j if j[0] == "match" else (j[0], j[1], j[2], j[3][1], j[5])), of(j))

    out = fill(name, {job_key(j): j for j in jobs}, key, one, 25)
    print("judge cost $%.3f in %d calls" % (cost["usd"], cost["calls"]))
    return out


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "evidence":
        evidence()
    elif step == "answers":
        answers()
    elif step == "judge":
        judge(load("answers.json"), "verdicts.json")
