# Can a simpler `--deep` beat the normal mode?

Written on 2026-12-24, before any answer was made. In `quality-test`, `--deep` lost to the normal mode in usefulness (4 to 14) and tied in novelty. A look at the code and one traced run showed why this may be:

- The methods only get the rewritten problem. The conflicts and resources of pass 1 do not reach them, and none of them uses the ideal result.
- The retry swaps the two conflicts, but the methods never see them, so it repeats the same input.
- Similar ideas are merged into long ones, and agreement of the methods counts as good, although all use the same model.
- The last pass does not ask whether an idea can work.

## The simpler version

1. Analyse the problem, with the prompt of pass 1.
2. Run the recommended 2-4 methods at the same time. Each gets the original problem and the whole analysis.
3. Check the ideas of each method with the check of the normal mode, against the same practical ideas.
4. Pick the best three ideas with different mechanisms. No merging, no retry.

## Test

- **Tuning:** the 20 problems that `quality-test` used for `--deep`, against the saved answers of the normal mode. At most two changes to the prompts or steps.
- **Result that counts:** 30 new problems, 5 for each method, used once. The normal mode (`route` with the method given, inventive ideas) and the simpler version both write new answers. The simpler version chooses its own methods.
- **Judging:** as in `quality-test`: three judges, both orders, majority, both answers rewritten to the same form, usefulness and novelty.

**Decision:** the simpler version replaces `--deep` only if it clearly wins in usefulness or novelty (p < 0.05) and does not clearly lose in the other. Otherwise `--deep` should be removed. With 30 problems, only large differences are visible, which is enough: a mode that takes longer has to be clearly better.

**Limit:** $2.

## Tuning

**`simple1`, as planned:** won 7 and lost 10 in usefulness (p = 0.63), won 11 and lost 6 in novelty (p = 0.33), against 4 to 14 and 9 to 9 for the old `--deep`. It took 145 seconds in the median. One judge gave its main reason for each of the 11 problems where this version had fewer votes in usefulness. Most reasons were that its ideas were speculative or unproven. The prompt for the choice had asked for the less obvious ideas.

**Change 1 (`simple2`):** the choice prefers proven mechanisms with few new parts.

**`simple2`:** won 6 and lost 8 in usefulness (p = 0.79), won 6 and lost 9 in novelty (p = 0.61). It took 160 seconds in the median. The change moved the ideas closer to the usual ones: less speculative, but no longer more novel.

## Stopped before the test that counts

This departs from the plan above. Neither version came close to a clear win on the tuning problems, where results tend to look better than on new ones, and 30 new problems need about 21 wins to 9 for p < 0.05. The remaining budget ($0.91) would also not have covered both a second change and the test. So the simpler version is **not shown to be better**, which is not the same as shown to be equal. The 30 new problems were never written.

**Cost:** $1.09.
