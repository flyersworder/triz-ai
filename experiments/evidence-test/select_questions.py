"""Pick the power electronics questions from drafts.json by the rule in plan.md."""

import json

import run

folder = run.ROOT / "power"
drafts = json.loads((folder / "drafts.json").read_text())
clean = [d for d in drafts if d["suitable"] and d["hint"] == "none" and not d["bad"]]
keys = ("topic", "question", "solution", "patent", "title", "url")
rows = [{"n": n, **{k: d[k] for k in keys}} for n, d in enumerate(clean[:30], 1)]
(folder / "questions.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
print(len(drafts), "drafts,", len(clean), "without a hint or an unsupported claim, first 30 used")
