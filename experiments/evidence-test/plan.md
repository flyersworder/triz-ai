# Patents or web search: test plan

Written on 2026-12-23, before any answers were generated.

## Question

Does triz-ai give better solutions with patents from a local database, with web search results, with both, or with neither?

## Versions

Each of the 30 questions is answered with the same contradiction and the same TRIZ principles. Only the evidence in the solution prompt changes.

| Version | Evidence |
|---|---|
| A | none |
| B | patents, from a separate database of 2,000 random US battery patents filed 2005-2023 |
| C | web search (Parallel, through OpenRouter) |
| D | half patents, half web |

- B, C and D get the same number of items, at most four, and at most 700 characters each.
- The source patent and its family are not in the database. Web results that show the source patent, by number, title or copied text, are removed.
- triz-ai's own prompt and default model write the answers, twice per version.

## Measures

1. **Main: blind comparison.** A judge model from another company sees two answers without their origin and picks the more useful one. Every pair is judged in both orders.
2. **Second: known solution.** The judge rates whether an answer contains the core idea of the source patent.

A question is won by the version that gets more votes on it. Equal votes are a tie.

## Decision rule

- Winning 21 of 30 questions is unlikely to be luck (about 2% if both are equal). With ties, the bar is the equivalent sign test at 5% (two-sided).
- **The database earns its place in `analyze`** only if B beats C, or D beats C, by that rule.
- **Noise check:** two sets of answers from the same version (C) are compared the same way. If one "beats" the other, the judge is too noisy to trust.
- A sample of the judged pairs goes to a person, without the judge's choice, to check that they agree.

## Limits

Battery problems only. 2,000 patents are a small part of the 115,053 that match. The test covers solution directions, not novelty checks or the contradiction matrix.

## Changes before the first full run

- The search engine was Exa at first. Half of its results had only about 250 characters, against about 720 for a patent abstract, so the versions would not have had equal text. Parallel returns long text for every result.
- Three questions (2, 17 and 30) were used to try out the scripts with versions A and C. Nothing in the design was changed because of their results.
- The contradiction matrix has no principles for question 5, in either direction. It uses the four most common principles of its improving parameter. All versions share them.
- If no patent is close enough to a question, triz-ai uses none. B then has no evidence, C keeps its web results and D has only web results, as in real use. Such questions still count.

## Second round: judges (written 2026-12-24, before any of these judges saw an answer)

Nobody with battery knowledge is available to check the judges, so they are tested on pairs where the better answer is known.

- **Planted flaws:** 30 answers, one per question, 15 from patents and 15 from web search, without source mentions. Each gets a copy that is worse in two of its directions and otherwise identical, at about the same length. 10 copies break the problem's own constraint, 10 contain a physical error, 10 lose their specifics. A model that is not a judge candidate writes them, and the flaws are checked before use.
- **Pass mark:** at least 80% of the 60 judgements correct (30 pairs, both orders). "Equal" counts as wrong.
- **Panel:** three judges from three companies: an open flash model (Qwen, GLM or Kimi), a decision model, and a GPT or Gemini flash model. In each group, the candidate with the best score is used. DeepSeek wrote the answers, so it cannot be a judge.
- **Verdict:** the panel judges the answers without source mentions. A judge's vote on a question is the version it picked more often. The majority of the three votes wins the question. The decision rule stays the same.
- If no candidate in a group passes, that seat stays empty and the result says so.
- **Added after the first probe, before the panel was chosen:** nearly all candidates scored 57-60 of 60, so the flaws were too easy to choose between them. A harder set has 15 subtle errors (a few words in one direction), 15 wrong but impressive directions (a wrong mechanism with more numbers and detail) and 15 padded copies (same content, about 40% longer). The best candidate per group is the one with the most correct judgements on the 30 wrong copies. A judge that prefers the padded copy in more than 60% of its choices is excluded.
- **Panel, chosen by the harder set (correct of 60; padded copy preferred):** Qwen 3.8 Flash (53; 1 of 30), Gemini Decision 2 (57; 2 of 30), GPT-6 Luna (58; 0 of 30). Luna tied with Gemini 3.8 Flash and was used because Google already has a seat. The first-round judges scored 60 (Gemini 4 Hydrogen) and 59 (GPT-6.2 Sol).
- A decision model has no "equal" option. Its votes can still tie over the four judgements per question.

## Third round: power electronics (written 2026-12-24, before any answers)

- **Database:** 2,000 random US grants filed 2005-2023, one per family, from 53,559 in CPC H02M 1/3/5/7 and H03K 17.
- **Questions:** 90 random US applications published from March 2026 in the same classes, families left out of the database. Claude Sonnet 5.6 drafted a question and the patent's solution for each, and rejected patents without a clear conflict (14). Gemini 3.8 Flash checked every claim against the patent and looked for hints. The first 30 in random order without a hint or an unsupported claim are used.
- **Everything else as before:** same versions, evidence amounts, answer model, source filter and decision rule. The panel from the second round judges the answers without source mentions. Its instructions say "power electronics engineer" instead of "battery engineer".
- **Result over both fields:** the two rounds are also added up, 60 questions, with the same sign test.

## Correction: source mentions that were missed (written 2026-12-24, before judging again)

A code review found that some answers still named their source when the panel judged them. A keyword filter had decided which answers to clean, and it missed part numbers, companies and phrases such as "the cited work". A model (Gemini 3.8 Flash) then read all 595 cleaned answers and found such wording in 88 of 238 web answers, 15 of 120 patent answers, 31 of 118 with both, and 3 of 119 without evidence.

- Those answers are cleaned again until neither the filter nor the model finds a mention.
- Every comparison with a changed answer is judged again by all three judges. Verdicts on unchanged pairs stay.
- The new result replaces the old one, whatever it is. The old verdicts and texts stay in `panel-first.json` and `answers-clean-first.json`.
- **Outcome:** the conclusion did not change. Five power electronics answers could not be cleaned and are left out. The noise check now fails in power electronics (4-14, p = 0.03), so that field is not trusted on its own.

## Correction: one empty answer (written 2026-12-24, before writing it again)

A second code review found that one of the 600 answers was only a title followed by "..." (79 characters): power electronics, question 8, both sources, first answer. All others have three full directions.

- An answer now needs three directions of at least 100 characters each. All others pass this.
- That answer is written again with the same prompt and evidence. The first one that passes is used, and its comparisons are judged again. The five answers that could not be cleaned stay out.
- The new result replaces the old one, whatever it is.
- **Outcome:** both sources against web search is now 25-19 instead of 24-20. All other rows and the conclusion stay the same.
