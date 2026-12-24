# Are the ideas of `analyze` good?

Written on 2026-12-24, before any answer was made for this test. The reason: `analyze` now shows inventive and practical ideas, but only the technical contradiction method had been tested, and only by comparing whole answers. A look at three live answers of other methods showed two groups that were nearly the same, and references to patents from an unrelated field.

## Problems

60 new problems, 10 for each of the six methods, from many fields. A model writes them, and Claude Code checks them for hints at a solution. Problems 1-5 of each method are for finding faults (**first set**), 6-10 are for confirming the fixes (**second set**). The second set is not looked at before the fixes are final.

`analyze` runs as a user would run it, with `ideas="both"`, the method given, and a database of 100 battery patents. The patents fit almost none of the problems, so they show whether unrelated patents leak into the answers.

## Measures and pass marks

| Measure | Question to the judges | Pass mark |
|---|---|---|
| Overlap | Does an inventive idea have the same core solution as one of the practical ideas? | at most 20% of the inventive ideas |
| Novelty | Which group is more novel, inventive or practical? | inventive wins at least 70% of the decided problems, over all and for the five untested methods |
| Fit | Does the idea address the stated problem? | at most 10% of the ideas do not |
| Errors | Does the idea contain a clear technical error that would make it fail? | at most 10% of the ideas |
| Leaks | Does an idea refer to a patent or source that does not fit the problem? (text search) | none |

All measures count for each kind of idea. Overlap and novelty also count for each method, but 5 problems per method only show large differences.

## Judges

Two models from different companies that did not write the answers. An idea fails only if both say so. **They are tested first** on planted cases: ideas with an error that another model put in, ideas from another problem or that only measure something, and practical ideas in other words. A measure is used only if the judges find at least 75% of the planted cases. If they do not, it is reported as not measured.

## Steps

1. First set, with the code as it is.
2. Fix what fails. Fixes may be tried on the first set as often as the budget allows.
3. Second set, once, with the final code. This result counts, also if it fails.

**Limit:** $3.

## Addition: `--deep`

Written while the first set was being judged, before any result was seen. `--deep` was only compared with the old `analyze`, which had no check of its ideas.

- **Problems:** 20 of the second set: numbers 6, 7 and 8 of each method, and number 9 of the two contradiction methods. `--deep` chooses its own methods.
- **Comparison:** its best 3 suggestions by ideality against the 3 inventive ideas of the final code, in usefulness and novelty, both rewritten to the same form. Judges and majority as for novelty above.
- **Decision:** `--deep` keeps its place only if it clearly wins in usefulness or novelty (p < 0.05) and does not clearly lose in the other. Otherwise it is marked as experimental.
- With 20 problems, only large differences are visible. The total limit stays $3.

## First set, with the code as it was

- **Overlap failed:** 33 of 90 inventive ideas (37%) repeated a practical one, in all six methods.
- **Novelty failed:** the inventive group won 17 of 26 decided problems (65%), and 12 of 21 (57%) for the five untested methods.
- **Fit and errors passed:** 1 of 90 inventive ideas did not address the problem, 2 of 90 had a clear error, and no practical idea did.
- **Leaks were not measured.** The script did not set up the database, so no answer had a patent. This was fixed before the next run.
- **The judges passed:** both found 22 of 25 planted errors, 24 of 25 ideas that only measure something, and 25 of 25 repeated ideas. False alarms by both: 0 of 25 for errors, 0 of 50 for repeated ideas.

**Fixes:** the check of the ideas now runs for all methods. It sees the practical ideas, and replaces inventive ones that repeat them. The cutoff for patents went from 1.0 to 0.96: at 1.0, 9 of 60 problems outside of batteries had a battery patent, at 0.96 only 1, while 29 of 30 battery problems keep at least one.

## First set, with the fixes

Overlap 4 of 90 (4%), novelty 28 of 30 (93%), five untested methods 23 of 25 (92%), fit 1 of 90, errors 3 of 90. No patent reached any of the 30 problems. All marks pass, so this code (commit e7cb34d) is the final one for the second set.

Added before the second set was run: a comparison of the inventive ideas before and after the fixes, for usefulness, on the first set. It shows whether the novelty was bought with worse ideas. It does not decide anything by itself, but a clear loss (p < 0.05) has to be reported.

## Second set: the result

| Measure | Result | Pass mark |
|---|---|---|
| Overlap | 1 of 90 inventive ideas | passed |
| Novelty | inventive won 28 problems, practical 1, 1 tie; five untested methods 23, 1, 1 | passed |
| Fit | 0 of 90 inventive and 0 of 90 practical ideas do not address the problem | passed |
| Errors | 4 of 90 inventive and 0 of 90 practical ideas | passed; function analysis had 2 of 15 |
| Leaks | none, but no patent reached any problem | passed |

**Before and after the fixes** (first set, inventive ideas only): the new ones were more novel for 29 of 30 problems. In usefulness they won 10 and lost 15, with 5 ties (p = 0.42). That is not a clear loss, but a small one is possible. The judges disagreed: GPT-6 Luna preferred the old ideas, and Gemini Decision 2 the new ones.

**`--deep`** won 4 problems and lost 14 in usefulness (p = 0.03), and won 9 and lost 9 in novelty. By the rule above, it is marked as experimental. It took 184 seconds in the median.

**Cost:** $2.03.

## Limits

- All judges are AI models. No engineer checked the ideas. The judges were tested on planted errors that another model wrote, which may be easier to find than real ones. They missed 3 of 25.
- They were not tested on novelty or usefulness.
- 5 problems per method and set only show large differences between methods.
- Claude Code designed and ran this test, and changed the code between the two sets.
- `--deep` ran with the default model for all steps, without patents or research tools.
