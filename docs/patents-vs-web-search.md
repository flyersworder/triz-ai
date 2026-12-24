# Does `analyze` need a patent database?

Tested on 2026-12-23 and 2026-12-24 with the default models of triz-ai 0.22. The versions, measures and decision rule were written down before the first full run. The three judges and the second field were added after the first results, with their rules written down before those answers were judged.

**Result:** no. On 60 problems from two fields, a database of 2,000 patents did not make the suggestions more useful, either on its own or added to web search. Web search won more often than patents and than no evidence, but not clearly enough to rule out chance.

The [scripts and data](https://github.com/flyersworder/triz-ai/tree/main/experiments/evidence-test) are in this repository. One command recomputes every number on this page.

> **Correction:** the first version of this page (0.22.1) said that web search made suggestions more useful. It relied on one judge and 30 battery problems. Three other judges and a second field did not confirm it.

## Method

- **Problems:** 30 on batteries and 30 on power electronics, each written from a real patent, without giving away its solution.
- **Versions:** the same contradiction, TRIZ principles, prompt and model for every version. Only the evidence changed: none, patents, web search, or half of each. Two answers per version.
- **Patents:** for each field, 2,000 random US patents filed 2005-2023, found with triz-ai's own search.
- **Web search:** Parallel, through OpenRouter.
- **Equal amounts:** up to four items per answer, up to 700 characters each.
- **No giveaways:** the patent behind each problem and its family were left out of the database. Web results that showed it were removed.
- **Judging:** three judges from three companies picked the more useful answer, in both orders. The majority decides. Mentions of patents, papers and websites were removed from the answers first, so that they would not reveal the source.

## Were the judges any good?

No engineer has checked the judges. Instead, we tested 20 models on pairs where the better answer is known: 30 copies with one planted error each, either subtle or dressed up with impressive numbers, and 15 copies padded with extra words. Each pair was judged in both orders. Scores ranged from 24 to 60 of 60.

| Judge | Correct, of 60 | Preferred the padded copy, of 30 |
|---|---|---|
| GPT-6 Luna | 58 | 0 |
| Gemini Decision 2 | 57 | 2 |
| Qwen 3.8 Flash | 53 | 1 |

These errors are easier to judge than two different, sensible answers. The test shows that the judges notice errors and are not fooled by length. It does not show that engineers would agree with them.

## Results

Problems won. p is from a two-sided sign test; below 0.05 is usually read as unlikely to be chance.

| Comparison (60 problems) | First won | Second won | Tie | p |
|---|---|---|---|---|
| Patents vs web search | 13 | 21 | 26 | 0.23 |
| Both vs web search* | 19 | 20 | 20 | 1.00 |
| No evidence vs patents | 24 | 13 | 23 | 0.10 |
| No evidence vs web search | 11 | 22 | 27 | 0.08 |
| No evidence vs both* | 19 | 22 | 18 | 0.76 |
| Web search vs web search (noise check) | 16 | 22 | 22 | 0.42 |

\* 59 problems: source mentions could not be removed reliably from the answers to one.

| By field | Batteries | Power electronics |
|---|---|---|
| Patents vs web search | 5-13 | 8-8 |
| Both vs web search | 12-10 | 7-10 |
| No evidence vs patents | 12-4 | 12-9 |
| No evidence vs web search | 5-10 | 6-12 |
| No evidence vs both | 8-14 | 11-8 |
| Web search vs web search (noise check) | 11-8 | 5-14 |

In power electronics, two sets of web search answers differed by 5-14, although they were made in the same way. Differences of that size can come from chance alone.

**Real solutions:** another judge checked whether an answer contained the core idea of the real patent. Of 120 answers per version, 27 did without evidence, 29 with patents, 30 with web search and 24 with both.

### The first judge

The first version of this page used Gemini 4 Hydrogen on the battery problems, with source mentions still in the answers. It preferred web search over patents 18-4 and over no evidence 19-3. Without source mentions, it still preferred web search over patents 16-4 on the 26 problems checked. It also got 60 of 60 in the test above, so web search may help a little with batteries. But the three judges of the panel saw a smaller difference, and no difference between patents and web search in power electronics.

## Limits

- A small effect would not show up with 60 problems.
- 2,000 patents are a small part of those that match (about 115,000 and 54,000), and only abstracts were used.
- The problems come from patents and contain a clear conflict. Everyday problems may differ.
- Only the technical contradiction method was tested. Not tested: `--deep`, novelty checks with `evaluate()`, `discover`, `evolve`, and the effect of patents on the contradiction matrix.
