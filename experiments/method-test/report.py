"""Print the results of both fields from the saved verdicts. Needs no API key."""

import collections
import json
import re
from math import comb
from pathlib import Path

HERE = Path(__file__).parent
EARLIER = HERE.parent / "evidence-test"
PAIRS = ["N-P", "D-N", "S-N", "noise", "D-N original", "F-P", "F-N", "S-Q"]
PAIRS += ["M-P", "M-N", "M-P novelty", "noise novelty"]


def sign(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(a, b), n + 1)) / 2**n) if n else 1.0


def winner(votes):
    c = collections.Counter(votes)
    return "left" if c["left"] > c["right"] else "right" if c["right"] > c["left"] else "tie"


def majority(votes):
    return next((s for s in ("left", "right") if votes.count(s) >= 2), "tie")


def show(label, results):
    c = collections.Counter(results)
    p = sign(c["left"], c["right"])
    print(f"  {label:22} {c['left']:3} - {c['right']:3}, {c['tie']:3} ties  p = {p:.3f}")


def main(file="panel.json", pairs=PAIRS):
    verdicts = {f: json.loads((HERE / f / file).read_text()) for f in ("battery", "power")}
    models = list(dict.fromkeys(v["model"] for v in verdicts["battery"]))
    # The corrected matrix changes only contradictions between classic parameters
    groups = {"classic parameters": set(), "modern parameters": set()}
    for field in verdicts:
        for e in json.loads((EARLIER / field / "evidence.json").read_text()):
            modern = max(e["improving"], e["worsening"]) > 39
            groups["modern parameters" if modern else "classic parameters"].add((field, e["n"]))
    for pair in pairs:
        print(pair, "(left - right)")
        # Per question and judge: both orders together. Then the majority of the judges.
        votes = collections.defaultdict(lambda: collections.defaultdict(list))
        for field, rows in verdicts.items():
            for v in rows:
                if v["pair"] == pair:
                    votes[field, v["n"]][v["model"]].append(v["won"])
        won = {q: {m: winner(v) for m, v in by.items()} for q, by in votes.items()}
        panel = {q: majority(list(w.values())) for q, w in won.items()}
        show("panel, both fields", panel.values())
        for field in verdicts:
            show(field, [w for q, w in panel.items() if q[0] == field])
        if pair.startswith("M-"):
            for name, group in groups.items():
                show(name, [w for q, w in panel.items() if q in group])
        for model in models:
            show(model.split("/")[1], [w[model] for w in won.values()])
    if file != "panel.json":
        return
    matches = collections.defaultdict(collections.Counter)
    for field in verdicts:
        for m in json.loads((HERE / field / "match.json").read_text()):
            matches[m["version"]][m["match"]] += 1
    print("contains the known solution", {v: dict(c) for v, c in matches.items()})
    words = collections.defaultdict(list)
    for field in verdicts:
        for a in json.loads((HERE / field / "answers-form.json").read_text()):
            texts = re.split(r"\n\n(?=\d\. )", a["answer"])
            words[a["version"]] += [len(t.split()) for t in texts]
    print("mean words per direction", {v: round(sum(w) / len(w)) for v, w in words.items()})


if __name__ == "__main__":
    print("ROUNDS 1 AND 2")
    main()
    print("\nROUND 3, CHOICE")
    main("choice-panel.json", ["W-P", "W-P novelty", "B-P", "B-P novelty", "V-P", "V-P novelty"])
    print("\nROUND 3, TEST")
    main("test-panel.json", ["W-P", "W-P novelty", "W-M"])
