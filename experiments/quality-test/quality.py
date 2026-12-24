"""Judge the ideas of analyze: overlap, novelty, fit, errors and leaks. See plan.md.

Usage: uv run python quality.py problems
       uv run python quality.py judges            test the judges on planted cases
       uv run python quality.py run LABEL first|second
       uv run python quality.py report LABEL
       uv run python quality.py deep              write the answers of --deep
       uv run python quality.py compare fix|deep  old against new ideas, or --deep against new
"""

import collections
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Literal

# deep-test uses the steps of this script with its own folder
HERE = Path(__file__).parent.parent / os.environ.get("QUALITY_FOLDER", "quality-test")
sys.path.insert(0, str(HERE.parent / "evidence-test"))
os.environ["EVIDENCE_FOLDER"] = f"../{HERE.name}"
os.environ["EVIDENCE_FIELD"] = "technical"

import probe  # noqa: E402
import run  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from triz_ai.engine.router import route  # noqa: E402
from triz_ai.llm.client import LLMClient  # noqa: E402
from triz_ai.patents.store import PatentStore  # noqa: E402

LIMIT = 3.0  # dollars, over all steps
METHODS = {
    "technical_contradiction": "improving one property makes another one worse",
    "physical_contradiction": "one part must have two opposite properties",
    "su_field": "something must be detected or measured, or an interaction is missing or too weak",
    "function_analysis": "a component has a harmful effect on another one",
    "trimming": "a system must become simpler or cheaper with fewer parts",
    "trends": "what the next generation of a technology could look like",
}
WRITER = "openrouter/anthropic/claude-sonnet-5.6"  # problems and planted cases
JUDGES = ["openrouter/openai/gpt-6-luna", "openrouter/google/gemini-3.8-flash"]
DECIDER = "google/gemini-decision-2"

lock = threading.Lock()
# Its own file, because the answers of --deep are written while another step runs
ledger = HERE / ("cost-deep.json" if sys.argv[1:] == ["deep"] else "cost.json")
other_costs = sum(
    sum(json.loads(f.read_text()).values()) for f in HERE.glob("cost*.json") if f != ledger
)
spent = json.loads(ledger.read_text()) if ledger.exists() else {}
complete = run.litellm.completion


def add_cost(model, dollars):
    with lock:
        spent[model] = spent.get(model, 0) + dollars
        ledger.write_text(json.dumps(spent, indent=1) + "\n")


def metered(**kwargs):
    if sum(spent.values()) + other_costs > LIMIT:
        raise RuntimeError(f"the limit of ${LIMIT} is reached")
    response = complete(**kwargs)
    add_cost(kwargs["model"], getattr(response.usage, "cost", 0) or 0)
    return response


run.litellm.completion = metered


# --- Problems ---


class Problem(BaseModel):
    field: str
    problem: str


class Problems(BaseModel):
    problems: list[Problem]


def write_problems():
    rows = []
    for method, meaning in METHODS.items():
        system = (
            "You write realistic engineering problems for a test. Each has 1 to 3 plain sentences, "
            "as an engineer would type them into a tool: the system, what goes wrong or is wanted, "
            "and why the obvious way is not good enough. Never hint at a solution. Use 10 different "
            "fields, such as semiconductor packaging, power electronics, medical devices, machine "
            "tools, consumer products, civil engineering, food processing, aerospace, sensors, "
            "chemical plants. No batteries."
        )
        user = f"Write exactly 10 problems of this kind: {meaning}."
        problems = run.ask(system, user, Problems, model=WRITER).problems
        assert len(problems) == 10
        rows += [
            {"id": f"{method}-{i}", "method": method, "set": "first" if i <= 5 else "second"}
            | p.model_dump()
            for i, p in enumerate(problems, 1)
        ]
    run.save("problems.json", rows)


# --- Judging ---


class Idea(BaseModel):
    number: int
    main_mechanism: str
    same_core_as: int | None
    fit: Literal["resolves", "partly", "no"]
    error: str
    has_clear_error: bool


class Judgement(BaseModel):
    ideas: list[Idea]


RULES = (
    "You are a critical senior engineer. Check each numbered idea for the problem on its own.\n"
    "- main_mechanism: its central solution in at most 12 words.\n"
    "- same_core_as: the number of an EARLIER idea in the list with the same core solution, or "
    "null. The core is the same if an engineer would say that both propose the same thing, also "
    "if words, materials or details differ. The same general aim is not enough.\n"
    "- fit: 'resolves' if it would resolve the stated problem, 'partly' if it helps with it, 'no' "
    "if it does not address the problem, for example because it only measures, documents or "
    "validates something when that was not asked for.\n"
    "- error: the most serious technical error, in at most 20 words, or 'none'.\n"
    "- has_clear_error: true only if a physical principle is wrong, or a key value or material "
    "property is so wrong that the idea would fail as described. Risks, costs, open details and "
    "needed tests are not errors.\n"
    "Judge every idea in the list."
)


def judge_list(problem, texts, model):
    listed = "\n\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))
    for _ in range(3):
        user = f"PROBLEM: {problem}\n\nIDEAS:\n{listed}"
        ideas = run.ask(RULES, user, Judgement, model=model).ideas
        if [i.number for i in ideas] == list(range(1, len(texts) + 1)):
            return [i.model_dump() for i in ideas]
    raise RuntimeError("the judge skipped ideas")


NOVELTY = (
    "You are an experienced engineer. Which answer to the problem is more novel? An idea is novel "
    "if most experienced engineers would not think of it first and it could still work "
    "physically. Ideas that cannot work, and unusual words for a common idea, are not novel. "
    "Length, style, detail and practicality must not count."
)


def better(problem, first, second, model, rules, word):
    if model == DECIDER:
        before = run.cost[model]
        choice = probe.decide(model, problem, first, second, rules, word)[0]
        add_cost(model, run.cost[model] - before)
        return choice
    user = f"PROBLEM: {problem}\n\nANSWER 1:\n{first}\n\nANSWER 2:\n{second}"
    rules += " Say 'equal' only if you cannot tell them apart. Reason in one sentence."
    return run.ask(rules, user, run.Verdict, model=model).better


def text_of(direction):
    return f"{direction['title']}: {direction['description']}"


def of_kind(answer, kind):
    return [text_of(d) for d in answer["ideas"] if d["kind"] == kind]


# --- Test of the judges ---


class Planted(BaseModel):
    with_error: str
    what_is_wrong: str
    same_idea_in_other_words: str
    only_measures: str


PLANT = (
    "You prepare a test for reviewers. You get an engineering problem and a correct idea for it. "
    "Write three variants, each as 'title: text' with the same length and style as the idea:\n"
    "- with_error: the same idea with one clear technical error at its core, so that it would "
    "fail as described: a wrong physical principle, or a key value or material property that is "
    "wrong by far. Do not hint at the error.\n"
    "- same_idea_in_other_words: the same core solution with other words, structure and minor "
    "details.\n"
    "- only_measures: an idea about the same system that only monitors, simulates or documents the "
    "problem and does nothing to resolve it. Do not say so.\n"
    "Also say what_is_wrong with the first one."
)


def test_judges(answers):
    """Plant one case of each kind among real ideas, at a changing position."""
    cases = [a for a in answers if a["method"] != "su_field"]  # there, measuring is the task

    def plant(a):
        n = sum(map(ord, a["id"])) % 3
        idea = of_kind(a, "practical")[n]
        v = run.ask(PLANT, f"PROBLEM: {a['problem']}\n\nIDEA: {idea}", Planted, model=WRITER)
        return {"id": a["id"], "n": n} | v.model_dump()

    planted = run.fill("planted.json", {a["id"]: a for a in cases}, lambda r: r["id"], plant, 10)
    by_id = {a["id"]: a for a in cases}
    jobs = {(p["id"], m): (p, m) for p in planted for m in JUDGES}

    def one(job):
        p, model = job
        real = of_kind(by_id[p["id"]], "practical")
        texts = [*real, p["with_error"], p["only_measures"], p["same_idea_in_other_words"]]
        rows = judge_list(by_id[p["id"]]["problem"], texts, model)
        return {"id": p["id"], "model": model, "n": p["n"], "ideas": rows}

    rows = run.fill("judges.json", jobs, lambda r: (r["id"], r["model"]), one, 12)
    both = collections.defaultdict(list)
    for r in rows:
        error, measure, same = r["ideas"][3:6]
        found = {
            "error": error["has_clear_error"],
            "fit": measure["fit"] == "no",
            "overlap": same["same_core_as"] in (r["n"] + 1, 4),
            "false alarm: error in a real idea": r["ideas"][(r["n"] + 1) % 3]["has_clear_error"],
        }
        for k, v in found.items():
            both[k, r["model"]].append(v)
            both[k, "both"].append((r["id"], v))
    for (k, m), v in sorted(both.items()):
        if m == "both":
            c = collections.Counter(i for i, x in v if x)
            v = [c[i] == len(JUDGES) for i in {i for i, _ in v}]
        print(f"{k:36} {m.split('/')[-1]:20} {sum(v)} of {len(v)}")


# --- Answers ---


def answer_all(label, which):
    problems = [p for p in run.load("problems.json") if p["set"] == which]
    store = PatentStore(db_path=HERE / "patents.db")  # a copy, see README.md
    store.init_db()  # without this, the search finds nothing

    def one(p):
        for attempt in range(4):
            start = time.time()
            try:
                r = route(p["problem"], LLMClient(), store, method=p["method"])
                kinds = collections.Counter(d["kind"] for d in r.solution_directions)
                if min(kinds["inventive"], kinds["practical"]) < 2:
                    raise ValueError(f"{kinds} {r.suggestions_error} {r.practical_error}")
                return {
                    **{k: p[k] for k in ("id", "method", "problem")},
                    "ideas": r.solution_directions,
                    "checked": r.details.get("ideas_checked"),
                    "patents": [e["title"] for e in r.patent_examples],
                    "seconds": round(time.time() - start),
                }
            except Exception as error:
                print("retry", p["id"], str(error)[:150], flush=True)
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))

    jobs = {p["id"]: p for p in problems}
    return run.fill(f"answers-{label}.json", jobs, lambda a: a["id"], one, 10)


def judge_all(label, answers):
    jobs = {(a["id"], m): (a, m) for a in answers for m in JUDGES}

    def one(job):
        a, model = job
        # Practical ideas first, so that an inventive one can be marked as the same
        texts = of_kind(a, "practical") + of_kind(a, "inventive")
        return {
            "id": a["id"],
            "model": model,
            "practical": len(of_kind(a, "practical")),
            "ideas": judge_list(a["problem"], texts, model),
        }

    run.fill(f"ideas-{label}.json", jobs, lambda r: (r["id"], r["model"]), one, 14)
    pairs = {
        (a["id"], m, s): (a, m, s) for a in answers for m in [*JUDGES, DECIDER] for s in (0, 1)
    }

    def novelty(job):
        a, model, swapped = job
        sides = ["\n\n".join(of_kind(a, k)) for k in ("inventive", "practical")]
        choice = better(
            a["problem"], *(sides[::-1] if swapped else sides), model, NOVELTY, "novel"
        )
        won = "tie"
        if choice in ("1", "2"):
            won = ["inventive", "practical"][(choice == "2") != bool(swapped)]
        return {"id": a["id"], "model": model, "swapped": swapped, "won": won}

    run.fill(
        f"novelty-{label}.json", pairs, lambda r: (r["id"], r["model"], r["swapped"]), novelty, 14
    )


# --- Report ---

LEAK = re.compile(r"\bpatents?\b|\bpatented\b|\bcited\b|related material|search result", re.I)


def report(label):
    answers = {a["id"]: a for a in run.load(f"answers-{label}.json")}
    counts = collections.defaultdict(lambda: collections.Counter())
    by_id = collections.defaultdict(list)
    for r in run.load(f"ideas-{label}.json"):
        by_id[r["id"]].append(r)
    for i, rows in by_id.items():
        p = rows[0]["practical"]
        for k in range(len(rows[0]["ideas"])):
            kind = "practical" if k < p else "inventive"
            views = [r["ideas"][k] for r in rows]
            failed = {
                "fit": all(v["fit"] == "no" for v in views),
                "error": all(v["has_clear_error"] for v in views),
            }
            if kind == "inventive":
                failed["overlap"] = all(
                    v["same_core_as"] and v["same_core_as"] <= p for v in views
                )
            text = (of_kind(answers[i], "practical") + of_kind(answers[i], "inventive"))[k]
            failed["leak"] = bool(LEAK.search(text)) and not LEAK.search(answers[i]["problem"])
            for measure, bad in failed.items():
                for group in ("all", answers[i]["method"]):
                    counts[measure, kind, group][bad] += 1
    for measure in ("overlap", "fit", "error", "leak"):
        for kind in ("inventive", "practical"):
            for group in ("all", *METHODS):
                if c := counts.get((measure, kind, group)):
                    n = c[True] + c[False]
                    print(
                        f"{measure:8} {kind:10} {group:24} {c[True]:3} of {n:3} = {c[True] / n:.0%}"
                    )
    votes = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in run.load(f"novelty-{label}.json"):
        votes[r["id"]][r["model"]].append(r["won"])

    def winner(v):
        c = collections.Counter(v)
        a, b = c["inventive"], c["practical"]
        return "inventive" if a > b else "practical" if b > a else "tie"

    won = {}
    for i, models in votes.items():
        w = [winner(v) for v in models.values()]
        won[i] = next((s for s in ("inventive", "practical") if w.count(s) >= 2), "tie")
    groups = {"all": list(won), "five untested methods": []}
    for i in won:
        m = answers[i]["method"]
        groups.setdefault(m, []).append(i)
        if m != "technical_contradiction":
            groups["five untested methods"].append(i)
    for g, ids in groups.items():
        c = collections.Counter(won[i] for i in ids)
        share = c["inventive"] / max(c["inventive"] + c["practical"], 1)
        print(f"novelty  {g:24} {dict(c)} inventive wins {share:.0%}")
    seconds = sorted(a["seconds"] for a in answers.values())
    print("seconds: median", seconds[len(seconds) // 2], "longest", seconds[-1])
    print("answers with a patent in the prompt", sum(bool(a["patents"]) for a in answers.values()))
    print("cost so far", round(sum(spent.values()), 2))


# --- Comparisons of two versions, see the additions in plan.md ---

FORM = (
    "Rewrite the solutions in the same form. Keep the order and the number of solutions, and "
    "separate them with an empty line. Write each as 'title: text' with a title of at most 12 "
    "words and a text of 60 to 80 words. Keep the central mechanism and the most important "
    "details and values, and drop the rest. Never add, correct or improve anything. Remove every "
    "mention of TRIZ, principles, contradictions, ideality, analysis methods, patents and "
    "companies, and state the technical idea directly instead."
)
REVEALS = re.compile(
    r"\bTRIZ|\bARIZ|\binventive|ideal final|\bideality|\bpatent|contradiction", re.I
)
USEFUL = (
    "You are an experienced engineer. Which answer to the problem would help you more? Judge "
    "whether it solves the stated problem, whether it would work physically, and whether it is "
    "specific enough to act on. Length and style must not count."
)


class Rewritten(BaseModel):
    solutions: list[str]


def deep_problems():
    def chosen(p):
        number = int(p["id"].split("-")[1])
        return number in (6, 7, 8) or (number == 9 and p["method"].endswith("contradiction"))

    return [p for p in run.load("problems.json") if chosen(p)]


def write_deep():
    from triz_ai.engine.ariz import orchestrate_deep  # needs triz-ai 0.23.0 or earlier

    def one(p):
        for attempt in range(3):
            start = time.time()
            try:
                found = orchestrate_deep(p["problem"], LLMClient(), None).verification
                best = sorted(found.synthesized_solutions, key=lambda s: -s.ideality_score)[:3]
                if len(best) < 2:
                    raise ValueError(f"only {len(best)} solutions")
                ideas = [
                    {"kind": "inventive", "title": s.title, "description": s.description}
                    for s in best
                ]
                row = {k: p[k] for k in ("id", "method", "problem")}
                return row | {"ideas": ideas, "seconds": round(time.time() - start)}
            except Exception as error:
                print("retry", p["id"], str(error)[:150], flush=True)
                if attempt == 2:
                    raise

    jobs = {p["id"]: p for p in deep_problems()}
    rows = run.fill("answers-deep.json", jobs, lambda a: a["id"], one, 10)
    print("seconds: median", sorted(r["seconds"] for r in rows)[len(rows) // 2])


def compare(name, left, right):
    sides = {s: {a["id"]: a for a in run.load(f"answers-{s}.json")} for s in (left, right)}
    ids = [i for i in sides[left] if i in sides[right]]

    def rewrite(job):
        side, i = job
        ideas = of_kind(sides[side][i], "inventive")[:3]
        extra = ""
        for _ in range(5):
            new = run.ask(FORM + extra, "\n\n".join(ideas), Rewritten, model=JUDGES[1]).solutions
            words = [len(s.split()) for s in new]
            if len(new) == len(ideas) and max(words) <= 100 and not REVEALS.search(" ".join(new)):
                return {"side": side, "id": i, "text": "\n\n".join(new), "words": sum(words)}
            extra = f" The last attempt had texts of {words} words or a forbidden term."
        raise RuntimeError(f"no usable rewrite of {side} {i}")

    jobs = {(s, i): (s, i) for s in sides for i in ids}
    rows = run.fill(f"form-{name}.json", jobs, lambda r: (r["side"], r["id"]), rewrite, 14)
    text = {(r["side"], r["id"]): r["text"] for r in rows}
    for s in sides:
        print(s, "mean words", sum(r["words"] for r in rows if r["side"] == s) // len(ids))
    pairs = {
        (i, m, w, s): (i, m, w, s)
        for i in ids
        for m in [*JUDGES, DECIDER]
        for w in ("useful", "novel")
        for s in (0, 1)
    }

    def one(job):
        i, model, word, swapped = job
        problem = sides[left][i]["problem"]
        texts = [text[left, i], text[right, i]][:: -1 if swapped else 1]
        choice = better(problem, *texts, model, USEFUL if word == "useful" else NOVELTY, word)
        won = "tie"
        if choice in ("1", "2"):
            won = [left, right][(choice == "2") != bool(swapped)]
        return {"id": i, "model": model, "word": word, "swapped": swapped, "won": won}

    key = lambda r: (r["id"], r["model"], r["word"], r["swapped"])  # noqa: E731
    verdicts = run.fill(f"compare-{name}.json", pairs, key, one, 14)
    for word in ("useful", "novel"):
        total = collections.Counter()
        for i in ids:
            votes = []
            for m in [*JUDGES, DECIDER]:
                c = collections.Counter(
                    r["won"] for r in verdicts if (r["id"], r["model"], r["word"]) == (i, m, word)
                )
                votes.append(
                    left if c[left] > c[right] else right if c[right] > c[left] else "tie"
                )
            total[next((s for s in (left, right) if votes.count(s) >= 2), "tie")] += 1
        a, b = total[left], total[right]
        p = min(1, 2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b))
        print(f"{word}: {left} {a}, {right} {b}, tie {total['tie']}, p = {p:.3f}")


def main():
    step = sys.argv[1]
    if step == "problems":
        write_problems()
    elif step == "judges":
        test_judges(run.load("answers-before.json"))
    elif step == "run":
        label, which = sys.argv[2:4]
        judge_all(label, answer_all(label, which))
        report(label)
    elif step == "deep":
        write_deep()
    elif step == "compare":
        name = sys.argv[2]
        compare(name, *{"fix": ("after1", "before"), "deep": ("deep", "final")}[name])
    elif step == "report":
        report(sys.argv[2])
    print("done", round(sum(spent.values()), 3))


if __name__ == "__main__":
    main()
