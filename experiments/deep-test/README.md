# Is a simpler `--deep` worth keeping?

The old `--deep` lost to the normal mode in [`../quality-test`](../quality-test). This test tried a simpler version: analyze the problem once, run 2-4 TRIZ methods with that analysis, check every idea as the normal mode does, and pick the best three. **It did not clearly beat the normal mode, so `--deep` was removed.**

| Against the normal mode, 20 problems | Usefulness (won-lost-tie) | Novelty (won-lost-tie) | Median time |
|---|---|---|---|
| Old `--deep` | 4-14-2 | 9-9-2 | 184 s |
| `simple1`, prefers less obvious ideas | 7-10-3 | 11-6-3 | 145 s |
| `simple2`, prefers proven mechanisms | 6-8-6 | 6-9-5 | 160 s |

The test stopped before the planned run on 30 new problems, so it shows no evidence of a benefit, not that there is none. [plan.md](plan.md) has the rules, which were written first, and the reason for stopping. All judges are AI models, and only the default model wrote the ideas.

`answers-*.json` has the ideas (`pool` is the number of ideas to pick from, or the ideas themselves), `form-*.json` the texts that the judges saw, `compare-*.json` the verdicts and `cost.json` the dollars for each model.

These recompute the results from the saved files, without model calls:

```bash
uv run --all-extras python experiments/deep-test/deep.py tune simple1
uv run --all-extras python experiments/deep-test/deep.py tune simple2
```

New answers need triz-ai 0.23.0 and `OPENROUTER_API_KEY` in `.env`.
