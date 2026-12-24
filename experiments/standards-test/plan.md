# Do the published standard solutions make the Su-Field ideas worse?

Written on 2026-12-24, before any answer.

Up to 0.23.0, triz-ai had 55 standard solutions, and 32 of them had a number that means something else in the published list of 76. The new version has the published 76, takes the names from the list instead of from the model, and gives the solution step the meaning of each standard, not only why it fits.

- **Problems:** the 10 Su-Field problems of `../quality-test`. They have been used for tuning before, but not for this change.
- **Versions:** `old` is commit 92b4b04, `new` is the branch with the published list. Both write new answers for each problem twice, with the default model and without patents. So there are 20 pairs, but only 10 different problems.
- **Judges and measures:** as in `../quality-test`: the inventive ideas are rewritten to the same length without TRIZ terms, and three AI judges compare them in both orders for usefulness and novelty.
- **Decision:** the new list is right and the old one is wrong, so it does not have to win. It is not merged as it is if it clearly loses in usefulness or novelty (p < 0.05).
- **Limit:** $1. 20 pairs show only large differences.

## Result

| New against old, 20 pairs | New won | Old won | Ties | p |
|---|---|---|---|---|
| Usefulness | 6 | 8 | 6 | 0.79 |
| Novelty | 7 | 9 | 4 | 0.80 |

**No clear loss, so the published list is used.** There is no sign that it makes the ideas better either. This does not show that both are equal: with 20 pairs, only large differences are visible, and the two answers to one problem are not independent. The time did not change (median 74 against 77 seconds). The new answers used 43 of the 76 standards. All judges are AI models.

**Cost:** $0.35.

`standards.py compare` recomputes the table from the saved files. `standards.py write old` needs the code of commit 92b4b04.
