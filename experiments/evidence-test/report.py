"""Recompute every number in docs/patents-vs-web-search.md from the saved files. Calls no model."""

import collections
import json

import panel
import run
import score


def load(path):
    return json.loads((run.ROOT / path).read_text())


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


def panels():
    both = []
    for offset, folder in ((0, "battery"), (100, "power")):
        both += [{**v, "n": v["n"] + offset} for v in load(f"{folder}/panel.json")]
    fields = {"battery": range(100), "power electronics": range(100, 200), "both": range(200)}
    for title, numbers in fields.items():
        print(f"\nPanel, {title}")
        panel.report([v for v in both if v["n"] in numbers])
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
    rows = [v for v in load("battery/verdicts.json") if v["kind"] == "match"]
    rows += load("power/match.json")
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
    solutions()
    recheck()
    print("\nFirst round, one judge")
    score.main()
