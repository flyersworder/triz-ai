# What improves the suggestions of `analyze`?

Written on 2026-12-24, before any answer was generated. This is a small test to show where to look next, not proof.

## Question

[Patents and web search made little difference](../evidence-test/README.md). What does: the TRIZ method, the `--deep` mode, or the model?

## Versions

All 60 questions from the evidence test (30 batteries, 30 power electronics), without patents or web search.

| | Version | Model | Answers |
|---|---|---|---|
| **N** | Normal `analyze`: contradiction, principles, suggestions | deepseek-v4.1-flash-1214 | Saved answers of version A, run 0 |
| **P** | Plain: no TRIZ | the same | 60 new |
| **D** | `analyze --deep` | the same | 60 new, the three solutions with the highest ideality score |
| **S** | Normal, with a stronger model | claude-sonnet-5.6 | 60 new, with the same principles as N |

P gets the prompt of N without its TRIZ parts:

> You are an expert engineer. Given a technical problem, generate 3 concrete solution directions that resolve it and are actionable and specific (not generic advice). For each, give a short title and 2-3 sentences explaining the approach.

## Comparisons

1. **N against P:** does TRIZ add anything?
2. **D against N:** is `--deep` worth waiting minutes instead of seconds?
3. **S against N:** does the model matter more than the method?
4. **Noise check:** N against the saved run 1 of the same version.

## Judging

- **Same form for all:** `gemini-3.8-flash`, which is not a judge, rewrites every answer, including those of N. It keeps three directions of at most 90 words each, adds nothing, and removes TRIZ terms and names of principles. Otherwise the judges could recognize the version or prefer the longer one.
- **Judges:** the same three as before (`qwen3.8-flash`, `gemini-decision-2`, `gpt-6-luna`), with the same instructions. Each sees every pair in both orders. The majority decides, as in `panel.py`.
- **Extra check for D:** shortening may remove what `--deep` is good at. D against N is therefore also judged with the original texts. This is reported, but does not decide.

## Rules

- **Clear result:** p < 0.05 in a two-sided sign test over all 60 questions, without ties. With 40 decided questions, that is 27 to 13.
- **If the noise check is clear too,** the judging is too noisy, and nothing is concluded.
- **The fields are not judged separately.** 30 questions are too few.
- **Every result is reported,** also if TRIZ adds nothing.

| Result | Next step |
|---|---|
| N does not clearly beat P | Rethink how `analyze` uses TRIZ, before any other feature |
| N clearly beats P | Keep the method, and look at the two rows below |
| D clearly beats N | Recommend `--deep`, and make it faster |
| D does not | Stop presenting `--deep` as the better mode |
| S clearly beats N | Recommend a stronger model for important problems, with its price |
| S does not | Keep the cheap default |

## What it cannot show

- **Small differences.** If one version is better in 70% of the decided questions, the test finds it about 70% of the time. At 60%, it finds it only about 20% of the time. "No clear difference" does not mean "equal".
- **One false alarm is possible.** With three comparisons, the chance is up to about 14%.
- **What engineers think.** All judges are AI models.
- **Other uses of TRIZ,** such as explaining a problem or teaching the method. Only the usefulness of the suggestions is judged.

## Cost

One `--deep` run and one verdict per judge were measured. The rest is estimated from these and the list prices.

| Step | Calls | Cost |
|---|---|---|
| D: 60 deep runs (about 19 calls and $0.007 each) | 1,140 | $0.45 |
| P: 60 plain answers | 60 | $0.05 |
| S: 60 answers from the stronger model | 60 | $1.30 |
| Rewriting 300 answers | 300 | $1.50 |
| Judging: 5 comparisons, 60 questions, 2 orders, 3 judges | 1,800 | $0.45 |
| **Total** | | **about $4** |

- **Pilot:** the first 5 questions of each field run first. If the rewriting loses content or a step fails, it is fixed before the rest runs. The pilot results are not used to change the rules.
- **Limit:** the run stops at $6.

## Change after the pilot

The first rewriting instruction asked for 80 to 110 words. The answers of `--deep` stayed 15 to 20% longer than the others, and some short answers were lengthened a little. The limit is now 90 words, and shorter texts are copied. This was decided from the lengths alone, before any verdict was read.

## Additions after the first results

P beat N by 56 to 0 and S beat N by 59 to 0, with 4 and 1 ties. This is so one-sided that a flaw in the test must be ruled out. These checks were added on the same day, after those results were known, so they explain the results and do not replace the rules above:

- **F, normal `analyze` written again today,** against P and N. The answers of N were a day older. If F does better than N, the age or the provider explains part of the result.
- **Q, the stronger model with the plain prompt,** against S. This shows whether TRIZ also makes a difference with a stronger model.
- **Known solutions:** `gpt-6-luna` checks for every version whether an answer contains the solution of the patent behind the question. This does not depend on the taste of a judge.

## Second round: the right matrix

While looking for the reason, we found that most of our contradiction matrix was wrong: 249 of 1,248 cells matched the published one. N, S and F used the wrong principles, so the first round says nothing about TRIZ itself. Written before the second round:

- **M, normal `analyze` with the published matrix.** The contradiction of each question stays the same as in N, so only the matrix changes. This changes the 33 questions whose two parameters are both classic (1-39). The other 27 use entries written by an AI model, as before.
- **Usefulness:** M against P (does TRIZ help now?) and M against N (did the correction help?), with the same judges and rules.
- **Novelty:** M against P, because TRIZ aims at novel ideas and usefulness alone may miss that. The judges were never tested on novelty, so this is only a hint. N against N2 is the noise check.
- **Decision:** the result over all 60 questions counts. The 33 classic questions are reported too, because only they can change.
- **If M still clearly loses to P in usefulness,** the matrix was not the main cause, and the way the prompt uses the principles is the next suspect.
- **Limit:** $2 more.

## Results of the second round

M lost to P in usefulness by 1 to 55, but won in novelty by 42 to 7. The correction of the matrix did not clearly change the usefulness (M against N: 27 to 19). So TRIZ gives more novel ideas, which are less workable.

## Third round: novel and workable

Written before the third round. The aim is to keep the novelty of M and to close the gap in usefulness.

- **W, two steps:** the ideas of M are given to the same model again. It checks whether each one can work, keeps its inventive core, and repairs or replaces it.
- **B, both kinds:** two practical solutions, written without TRIZ, and one inventive idea from the principles. The labels are removed before judging, so that the judges stay blind.

The questions are split, so that the choice and the test use different ones:

1. **Choice (30 questions with odd numbers):** W and B against P, in usefulness and novelty. The prompts may be revised once here.
2. **Test (30 questions with even numbers):** only the version with the higher sum of both win rates against P. Win rate means the share of the decided questions. It is compared with P in both respects, and with M in usefulness.

**Success** on the test questions needs all three:

- It clearly wins against P in novelty (p < 0.05).
- It wins at least 40% of the decided questions against P in usefulness.
- It clearly wins against M in usefulness (p < 0.05).

With 30 questions, only large differences are visible. **Limit:** $2.

**The one revision (after the first choice results).** W against P: 4 to 17 in usefulness, 25 to 1 in novelty. B against P: 1 to 21 and 21 to 2. One verdict of 720 is missing, because a judge gave no valid reply. It cannot change its question. One judge was asked why W lost 21 questions: mostly for complex mechanisms, added parts, and precise numbers without support. The prompt of W had asked for "dimensions or values". So **V** is W with another check prompt: simplest form, few added parts, no invented numbers, and how to handle the main risk. The better one of W, B and V goes to the test. There is no further revision.

## Results of the third round

**Choice (30 questions), against P:** V lost usefulness by 1 to 25 and won novelty by 24 to 2, so the revision made W worse. W went to the test.

**Test of W (the other 30 questions):**

| Comparison | Won | Lost | Ties | p |
|---|---|---|---|---|
| Novelty, against P | 24 | 2 | 4 | < 0.001 |
| Usefulness, against P | 3 | 17 | 10 | 0.003 |
| Usefulness, against M | 30 | 0 | 0 | < 0.001 |

**Two of the three conditions are met, so by our rule W is not a success.** It is more novel than P and clearly more useful than M, but it wins only 15% of the decided questions against P in usefulness, not 40%.

Not tested: whether a second step would improve P as well, whether W is as novel as M, and the other methods of `analyze`.

**Note:** M was written before a code review changed how general principles are chosen for blank cells of the classic matrix. This affects 2 of the 60 questions.
