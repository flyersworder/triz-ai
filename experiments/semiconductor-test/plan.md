# Do semiconductor examples improve the Su-Field ideas?

Written on 2026-12-24, before any problem or answer.

The 76 standard solutions are general. This test adds one short semiconductor example to each (`examples.json`), both in the list from which the model chooses and in the description that the solution step gets. The standards themselves stay the same.

- **Problems:** 20 new Su-Field problems from semiconductor design, manufacturing, packaging, test and power electronics, written by Claude Sonnet 5.6, which knows neither the standards nor the examples here.
- **Versions:** `plain` is the published list without examples, `examples` is the same list with them. One answer for each problem and version, with the default model and without patents.
- **Judges and measures:** as in `../quality-test`: the inventive ideas are rewritten to the same length without TRIZ terms, and three AI judges compare them in both orders for usefulness and novelty.
- **Decision:** the examples are added to triz-ai, as an option, only if they clearly win in usefulness or novelty (p < 0.05) and do not clearly lose in the other. Otherwise they are not added.
- **No tuning:** one run, and the examples are not changed after it.
- **Limit:** $1. 20 pairs show only large differences: about 15 wins to 5 are needed.

## Result

| Examples against plain, 20 pairs | Examples won | Plain won | Ties | p |
|---|---|---|---|---|
| Usefulness | 11 | 5 | 4 | 0.21 |
| Novelty | 6 | 6 | 8 | 1.00 |

**No clear win, so the examples are not added to triz-ai.** All three judges lean towards the examples in usefulness, but this can be chance. A small benefit is possible: 20 pairs show only large differences.

- The ideas did not copy the examples: by word overlap, 2 of 161 chosen standards had an example that an idea repeated, about as many as without examples (2 of 174).
- The time did not change (median 81 against 82 seconds).
- Claude wrote the examples, and no engineer has checked them. All judges are AI models.
- The rules were written before the run, but the commit with them was made a few seconds after it had started, because a commit hook failed first. Only a missing line ending was changed.

**Cost:** $0.40.

`semiconductor.py compare` recomputes the table from the saved files.
