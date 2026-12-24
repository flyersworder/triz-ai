# Do the new texts of principles, parameters, separation principles and trends make the ideas worse?

Written on 2026-12-24, before any answer.

The numbers and names did not change. New are: the descriptions of the 40 principles and of parameters 1-39 in our own words, a corrected principle 27, one more technique for separation between parts and whole, and the order of the last two stages of trend 4.

- **Problems:** the 30 problems of `../quality-test` for the three methods that use these texts: technical contradiction, physical contradiction and trends, 10 each. They have been used for tuning before, but not for this change.
- **Versions:** `old` is commit 5066034, `new` is the branch with the new texts. One answer for each problem and version, with the default model and without patents.
- **Judges and measures:** as in `../quality-test`: the inventive ideas are rewritten to the same length without TRIZ terms, and three AI judges compare them in both orders for usefulness and novelty.
- **Decision:** the new texts do not have to win. They are not merged as they are if they clearly lose in usefulness or novelty over all 30 problems (p < 0.05). The three methods are also shown separately, but 10 problems are too few to decide anything.
- **Limit:** $1. 30 pairs show only large differences.

## Result

| New against old, 30 pairs | New won | Old won | Ties | p |
|---|---|---|---|---|
| Usefulness | 12 | 13 | 5 | 1.00 |
| Novelty | 13 | 12 | 5 | 1.00 |

**No loss, so the new texts are used.** No method stands out either: the largest difference is 3 to 5 in usefulness for physical contradictions. This does not show that both are equal, because 30 pairs show only large differences.

- In 7 of 10 technical contradictions, both versions chose the same pair of parameters. The choice also varies between runs with the same texts, so this does not show an effect of the new texts.
- Principle 27 was recommended in only 1 (old) and 2 (new) of the 30 answers, so this test says nothing about its correction.
- The time did not clearly change (median 67 against 62 seconds). All judges are AI models.

**Cost:** $0.49.

`wording.py compare` recomputes the tables from the saved files. `wording.py write old` needs the code of commit 5066034.

After this test, one phrase in principle 35 was corrected ("thickness" to "consistency"). The comparison was not repeated.
