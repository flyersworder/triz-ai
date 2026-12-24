# Does TRIZ improve the suggestions of `analyze`?

The rules and results of each round are in [`plan.md`](plan.md), in the order in which they were written. The problems, contradictions and judges come from [`../evidence-test`](../evidence-test): 60 real problems about batteries and power electronics, and three AI judges.

## Result

**TRIZ makes the ideas more novel, but less useful than a plain prompt. A second step that checks them recovers part of the usefulness.** Each row counts problems by the majority of the judges:

| First against second | Measure | First won | Second won | Ties |
|---|---|---|---|---|
| TRIZ vs plain prompt | novelty | 42 | 7 | 11 |
| TRIZ vs plain prompt | usefulness | 1 | 55 | 4 |
| TRIZ with check vs plain prompt | novelty | 24 | 2 | 4 |
| TRIZ with check vs plain prompt | usefulness | 3 | 17 | 10 |
| TRIZ with check vs TRIZ | usefulness | 30 | 0 | 0 |
| `--deep` vs normal | usefulness | 23 | 26 | 11 |
| Claude Sonnet 5.6 vs default model, both with TRIZ | usefulness | 59 | 0 | 1 |

The rows with the check use the 30 problems that were not used to choose it. **The check missed our goal:** it had to win 40% of the decided problems against the plain prompt in usefulness, and won 15%. `analyze` has it because it clearly improves the TRIZ ideas. It also gives practical ideas from the plain prompt, in a separate group.

The last two rows were made with the wrong contradiction matrix of 0.22.2 and earlier. With the right matrix, usefulness did not clearly change (27 to 19, 14 ties).

## Limits

- All judges are AI models. They were tested on usefulness (see `../evidence-test`), but never on novelty.
- Only the technical contradiction method was tested, in two fields.
- Not tested: whether a check would improve the plain prompt too, and whether checked ideas are as novel as unchecked ones.
- The wording in `analyze` differs slightly from the tested one: it also asks for the names of the principles, and for one solution per idea instead of three. In a quick check on 16 of the problems with two judges, it won 52 of 64 verdicts against the unchecked ideas. That check is not saved here.

## Check the results

This recomputes every number above from the saved files, except the quick check. It needs no API key:

```bash
uv sync --all-extras
uv run python experiments/method-test/report.py
```

"left" is the first version of a pair and "right" the second:

| Version | Meaning |
|---|---|
| N, N2 | normal `analyze` with the wrong matrix (from `../evidence-test`), written twice for the noise check |
| F | N, written again on the day of the test |
| M | normal `analyze` with the right matrix ("TRIZ" above) |
| P | plain prompt without TRIZ |
| S, Q | Claude Sonnet 5.6 with and without TRIZ |
| D | `--deep`, which was removed after 0.23.0 |
| W | M with the check |
| V | W with a prompt for simpler designs, which did worse |
| B | two practical solutions and one inventive idea in one step |

## Files

`battery/` and `power/` hold one field each: `answers.json` (as written), `answers-form.json` (rewritten to the same length and without TRIZ terms, as the judges saw them), `panel.json` (verdicts), `match.json` (comparison with the solution of the real patent) and `cost.json` (dollars). Files that start with `choice-` and `test-` belong to the third round.

To run it again, set `OPENROUTER_API_KEY` in `.env`. `methods.py battery|power` makes the first two rounds, and `improve.py battery|power choice|test` the third. All rounds together cost about $8. Results will differ, because models change.

Claude Code designed and ran the experiment. No Claude model judged it.
