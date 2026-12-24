# Are the ideas of `analyze` good?

A test with 60 problems, 10 for each TRIZ method. [plan.md](plan.md) has the rules, which were written before each step, the results and the limits.

| File | Content |
|---|---|
| `problems.json` | The problems. The first set was used to find faults, the second one to confirm the fixes. |
| `answers-*.json` | Ideas on the first set (`before`, `after1`) and the second one (`final`), and those of `--deep` |
| `ideas-*.json`, `novelty-*.json` | Verdicts of the judges |
| `planted.json`, `judges.json` | Test of the judges |
| `form-*.json`, `compare-*.json` | Ideas before and after the fixes, and `--deep` against the normal mode |
| `cost*.json` | Dollars for each model |

## Check the results

These need no model calls:

```bash
uv run --all-extras python experiments/quality-test/quality.py report before   # or after1, final
```

## Run it again

It needs `OPENROUTER_API_KEY` in `.env`, and a database with patents as `patents.db` in this folder, which is not included. Saved rows are kept, so remove the files of a step to run it again. The steps are listed at the top of `quality.py`. `before` needs the code before commit e7cb34d. `deep` needs triz-ai 0.23.0, because `--deep` was removed after it.
