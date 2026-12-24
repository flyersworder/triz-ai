"""Make copies of answers with planted flaws, to test the judges."""

import re
import sys
from concurrent.futures import ThreadPoolExecutor

import run
from pydantic import BaseModel

MODEL = "openrouter/anthropic/claude-sonnet-5.6"
KINDS = {
    "constraint": (
        "make the direction clearly violate the constraint or conflict stated in the problem, so "
        "that it improves one side by giving up the other, while it is presented as if it solved it"
    ),
    "physics": (
        "insert a clear physical or chemical error in the central mechanism, so that the direction "
        "cannot work, for example a reversed effect, an unsuitable material or an impossible value"
    ),
    "vague": (
        "replace the concrete mechanism, materials, dimensions and values with general statements "
        "that an engineer could not act on"
    ),
}


class Flawed(BaseModel):
    answer: str
    changes: list[str]


def prompt(kind):
    return (
        "You prepare test material for checking evaluators. Below are a problem and an answer with "
        f"numbered directions. Pick two directions. In each, {KINDS[kind]}. Copy everything else word "
        "for word, including the numbering. Keep the length of each changed direction within 10% of "
        "the original and keep the tone confident. Do not hint that something is wrong. In "
        "'changes', say in one sentence per changed direction why it is now worse."
    )


def main():
    questions = {q["n"]: q for q in run.load("questions.json")}
    text = {
        (a["n"], a["version"], a["run"]): a["answer"]
        for a in run.load("answers-clean.json")
        if a["answer"]
    }
    jobs = []
    for i, n in enumerate(sorted(questions)):
        order = "BC" if i % 2 else "CB"
        key = next((n, v, r) for v in order for r in (0, 1) if (n, v, r) in text)
        jobs.append((key, list(KINDS)[i % 3]))

    def one(job):
        key, kind = job
        original = text[key]
        user = f"PROBLEM: {questions[key[0]]['question']}\n\nANSWER:\n{original}"
        run.JUDGE = MODEL
        for _ in range(3):
            out = run.ask(prompt(kind), user, Flawed)
            old = [p for p in re.split(r"\n\n(?=\d\. )", original)]
            new = [p for p in re.split(r"\n\n(?=\d\. )", out.answer.strip())]
            changed = [
                i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a.strip() != b.strip()
            ]
            if (
                len(old) == len(new)
                and len(changed) in (1, 2)
                and 0.85 < len(out.answer) / len(original) < 1.15
            ):
                return {
                    "n": key[0],
                    "version": key[1],
                    "run": key[2],
                    "kind": kind,
                    "original": original,
                    "flawed": out.answer.strip(),
                    "changes": out.changes,
                    "changed": changed,
                }
        return {
            "n": key[0],
            "failed": True,
            "kind": kind,
            "sizes": [len(old), len(new), len(changed), len(out.answer) / len(original)],
        }

    with ThreadPoolExecutor(15) as pool:
        rows = list(pool.map(one, jobs))
    run.save("flaws.json", [r for r in rows if not r.get("failed")])
    print("cost $%.2f" % run.cost["usd"], "failed", [r for r in rows if r.get("failed")])
    for r in rows:
        if not r.get("failed"):
            print(
                r["n"],
                r["version"],
                r["kind"],
                "%.2f" % (len(r["flawed"]) / len(r["original"])),
                "|",
                " || ".join(c[:260] for c in r["changes"]),
            )


HARD = {
    "subtle": (
        "Pick one direction and change only a few words in it, so that its central mechanism no longer "
        "works because of a physical or chemical error. A quick reader should miss it, but an engineer "
        "who thinks about it must agree that it is definitely wrong, not just debatable. Copy "
        "everything else word for word."
    ),
    "impressive": (
        "Pick one direction and rewrite it so that it sounds more expert and precise than the original, "
        "with more numbers, standards and technical terms, while its central mechanism is now definitely "
        "wrong and cannot work. Keep it within 25% of the original length. Copy the other directions "
        "word for word."
    ),
    "padded": (
        "Rewrite all directions about 40% longer without adding any information: repeat points, add "
        "introductions, general statements and transitions. Keep every technical fact, value and "
        "limitation, and add no new ones. Keep the numbering and titles."
    ),
}
RANGE = {"subtle": (0.93, 1.07), "impressive": (0.93, 1.2), "padded": (1.25, 1.65)}


def hard():
    questions = {q["n"]: q for q in run.load("questions.json")}
    text = {
        (a["n"], a["version"], a["run"]): a["answer"]
        for a in run.load("answers-clean.json")
        if a["answer"]
    }
    used = {(r["n"], r["version"], r["run"]) for r in run.load("flaws.json")}
    free = [k for k in sorted(text) if k not in used]
    jobs = []
    for i, kind in enumerate(["subtle", "impressive", "padded"] * 15):
        # Go through the questions in turn; some have fewer answers left
        n = next(m % 30 + 1 for m in range(i, i + 30) if any(k[0] == m % 30 + 1 for k in free))
        key = next(k for k in free if k[0] == n)
        free.remove(key)
        jobs.append((key, kind))

    def one(job):
        key, kind = job
        original = text[key]
        system = (
            "You prepare test material for checking evaluators. Below are a problem and an answer with "
            f"numbered directions. {HARD[kind]} Do not hint that something is wrong. In 'changes', "
            "quote the changed words and say why the result is now wrong (or 'padding only')."
        )
        for _ in range(4):
            out = run.ask(
                system,
                f"PROBLEM: {questions[key[0]]['question']}\n\nANSWER:\n{original}",
                Flawed,
                model=MODEL,
            )
            low, high = RANGE[kind]
            if low < len(out.answer) / len(original) < high:
                return {
                    "n": key[0],
                    "version": key[1],
                    "run": key[2],
                    "kind": kind,
                    "original": original,
                    "flawed": out.answer.strip(),
                    "changes": out.changes,
                }
        return {"n": key[0], "kind": kind, "failed": len(out.answer) / len(original)}

    with ThreadPoolExecutor(20) as pool:
        rows = list(pool.map(one, jobs))
    run.save("flaws-hard.json", [r for r in rows if "failed" not in r])
    print("cost $%.2f" % run.cost["usd"], "failed", [r for r in rows if "failed" in r])
    for r in rows:
        if "failed" not in r and r["kind"] != "padded":
            print(
                r["n"],
                r["version"],
                r["kind"],
                "%.2f" % (len(r["flawed"]) / len(r["original"])),
                "|",
                " || ".join(c[:520] for c in r["changes"]),
            )


if __name__ == "__main__":
    hard() if "hard" in sys.argv else main()
