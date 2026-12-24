"""Second, harder probe of the judge candidates: subtle, impressive and padded copies."""

import json
from concurrent.futures import ThreadPoolExecutor

import probe
import run

rows = run.load("flaws-hard.json")
load = run.load
run.load = lambda name: rows if name == "flaws.json" else load(name)
models = [m for g in probe.CHAT.values() for m in g] + [
    m for m in probe.DECISION if m != "levanto/sage2"
]
with ThreadPoolExecutor(len(models)) as pool:
    results = list(pool.map(probe.test, models))
saved = {}


def score(out):
    return sum(x["right"] for x in out if x["kind"] != "padded")


print(
    f"{'model':36} wrong copies/60  subtle/30 impressive/30 | padded: chose padded, original, equal | cost s"
)
for model, out, info in sorted(results, key=lambda r: -score(r[1] or [])):
    if out is None:
        print(model, "FAILED", info)
        continue
    saved[model] = out
    kind = {
        k: sum(x["right"] for x in out if x["kind"] == k)
        for k in ("subtle", "impressive", "padded")
    }
    pad = [x for x in out if x["kind"] == "padded"]
    equal = sum(x["choice"] == "equal" for x in pad)
    cost = run.cost[model] or run.cost["openrouter/" + model]
    print(
        f"{model:36} {score(out):8} {kind['subtle']:12} {kind['impressive']:12}        |"
        f" {len(pad) - kind['padded'] - equal:8} {kind['padded']:10} {equal:6}   | ${cost:.4f} {info}"
    )
(run.HERE / "probe-hard.json").write_text(json.dumps(saved, indent=1))
