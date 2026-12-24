"""Recompute every number in docs/patents-vs-web-search.md from the saved files. Calls no model."""

import collections
import json
from math import comb

import panel
import run
import score


def load(path):
    return json.loads((run.ROOT / path).read_text())


def fisher(a, b, c, d):
    """Two-sided p for the table a b / c d."""
    n, row, column = a + b + c + d, a + b, a + c

    def chance(x):
        return comb(row, x) * comb(n - row, column - x) / comb(n, column)

    possible = range(max(0, column - (n - row)), min(row, column) + 1)
    return sum(p for p in map(chance, possible) if p <= chance(a) + 1e-12)


def judges():
    print("Judge test, harder set: correct of 60 | padded copy preferred, of 30")
    for model, rows in sorted(
        load("battery/probe-hard.json").items(),
        key=lambda item: -sum(r["right"] for r in item[1] if r["kind"] != "padded"),
    ):
        right = sum(r["right"] for r in rows if r["kind"] != "padded")
        padded = [r for r in rows if r["kind"] == "padded"]
        chose = sum(not r["right"] and r["choice"] != "equal" for r in padded)
        print(f"  {model:36} {right:3} | {chose:3}")


def panels(file="panel.json"):
    both = []
    for offset, folder in ((0, "battery"), (100, "power")):
        both += [{**v, "n": v["n"] + offset} for v in load(f"{folder}/{file}")]
    fields = {"battery": range(100), "power electronics": range(100, 200), "both": range(200)}
    totals = {}
    for title, numbers in fields.items():
        print(f"\nPanel, {title}")
        totals[title] = panel.report([v for v in both if v["n"] in numbers])
    print("\nDo the fields differ? Fisher's exact test")
    for pair, (left, right) in totals["battery"].items():
        p = fisher(left, right, *totals["power electronics"][pair])
        print(f"  {pair:6} p={p:.2f}")
    # How often two judges disagree about a question that both decided
    votes = collections.defaultdict(collections.Counter)
    for v in both:
        votes[v["pair"], v["n"], v["model"]][v["won"]] += 1
    won = collections.defaultdict(list)
    for (pair, n, _), c in votes.items():
        if c["left"] != c["right"]:
            won[pair, n].append(c["left"] > c["right"])
    pairs = [w[i] == w[j] for w in won.values() for i in range(len(w)) for j in range(i)]
    print(f"\nTwo judges agree on {sum(pairs)} of {len(pairs)} decided pairs of verdicts")


def solutions():
    rows = load("power/match.json")
    if (run.ROOT / "battery/match.json").exists():  # from a new run
        rows += load("battery/match.json")
    else:
        rows += [v for v in load("battery/verdicts.json") if v["kind"] == "match"]
    print("\nAnswers with the core idea of the real patent")
    for version in "ABCD":
        mine = [r["match"] for r in rows if r["version"] == version]
        print(f"  {version}: {mine.count('yes')} of {len(mine)}")


def recheck():
    print("\nFirst round without source mentions (B-C)")
    for judge, rows in load("battery/recheck.json").items():
        votes = collections.defaultdict(collections.Counter)
        for v in rows:
            votes[v["n"]][v["won"]] += 1
        left = sum(c["left"] > c["right"] for c in votes.values())
        right = sum(c["right"] > c["left"] for c in votes.values())
        p = score.sign_test(left, right)
        print(f"  {judge}: {left}-{right} of {len(votes)}, p={p:.3f}")


if __name__ == "__main__":
    judges()
    panels()
    if all((run.ROOT / f / "panel-first.json").exists() for f in ("battery", "power")):
        print("\n--- Before the correction, when some answers still named their source ---")
        panels("panel-first.json")
        print("\n--- End of the old verdicts ---")
    solutions()
    recheck()
    print("\nFirst round, one judge")
    score.main()
