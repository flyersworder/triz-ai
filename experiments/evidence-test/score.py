"""Score the first round (one judge, verdicts.json) by the rules in plan.md."""

import collections
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).parent / "battery"


def sign_test(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(a, b), n + 1)) / 2**n) if n else 1.0


def main():
    verdicts = json.loads((HERE / "verdicts.json").read_text())
    answers = json.loads((HERE / "answers.json").read_text())
    pairs = [v for v in verdicts if v["kind"] == "pair"]
    matches = [v for v in verdicts if v["kind"] == "match"]
    print(
        f"{len(answers)} answers, {len(pairs)} comparisons, {len(matches)} known-solution checks"
    )
    for name in ("B-C", "D-C", "A-B", "A-C", "A-D", "noise"):
        votes = collections.defaultdict(collections.Counter)
        for v in pairs:
            if v["pair"] == name:
                votes[v["n"]][v["won"]] += 1
        left = sorted(n for n, c in votes.items() if c["left"] > c["right"])
        right = sorted(n for n, c in votes.items() if c["right"] > c["left"])
        raw = sum(votes.values(), collections.Counter())
        print(
            f"{name:6} left {len(left)} right {len(right)} tie {len(votes) - len(left) - len(right)}"
            f" p={sign_test(len(left), len(right)):.3f} | votes {dict(raw)} | left won {left} right won {right}"
        )
    both = collections.defaultdict(dict)
    for v in pairs:
        both[v["n"], v["pair"], v["run"]][v["swapped"]] = v["won"]
    print(
        "same verdict in both orders:",
        sum(x[False] == x[True] for x in both.values()),
        "of",
        len(both),
    )
    first = sum(v["won"] != "equal" and (v["won"] == "left") != v["swapped"] for v in pairs)
    print("first answer preferred:", first, "of", sum(v["won"] != "equal" for v in pairs))
    for version in "ABCD":
        rows = [m for m in matches if m["version"] == version]
        count = collections.Counter(m["match"] for m in rows)
        hit = {m["n"] for m in rows if m["match"] == "yes"}
        lengths = [len(a["answer"]) for a in answers if a["version"] == version]
        print(
            version,
            dict(count),
            "questions with a full match:",
            len(hit),
            sorted(hit),
            "| mean length",
            sum(lengths) // len(lengths),
        )


if __name__ == "__main__":
    main()
