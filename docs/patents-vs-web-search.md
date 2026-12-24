# Does `analyze` need a patent database?

Tested on 2026-12-23 and 2026-12-24 with the default models of triz-ai 0.22. The versions, measures and decision rule were written down before the first full run. The three judges and the second field were added after the first results, with their rules written down before those answers were judged.

**Result:** no. On 60 problems from two fields, a database of 2,000 patents did not make the suggestions more useful, either on its own or added to web search. Web search won more often than patents and than no evidence, but not clearly enough to rule out chance.

The [scripts and data](https://github.com/flyersworder/triz-ai/tree/main/experiments/evidence-test) are in this repository. One command recomputes every number on this page.

> **Correction:** the first version of this page (0.22.1) said that web search made suggestions more useful. It relied on one judge and 30 battery problems. Three other judges and a second field did not confirm it.

> **Not repeated since:** these numbers are for triz-ai 0.22. Since then, the contradiction matrix and the TRIZ texts were corrected. `analyze` now also gives practical ideas, which do not use the evidence, and checks the inventive ideas in a second step, which can rewrite or replace them. We expect evidence to matter less now, but have not measured it.

## Method

- **Problems:** 30 on batteries and 30 on power electronics, each written from a real patent, without giving away its solution.
- **Versions:** the same contradiction, TRIZ principles, prompt and model for every version. Only the evidence changed: none, patents, web search, or half of each. Two answers per version.
- **Patents:** for each field, 2,000 random US patents filed 2005-2023, found with triz-ai's own search.
- **Web search:** Parallel, through OpenRouter.
- **Equal amounts:** up to four items per answer, up to 700 characters each.
- **No giveaways:** the patent behind each problem and its family were left out of the database. Web results that showed it were removed.
- **Judging:** three judges from three companies picked the more useful answer, in both orders. The majority decides. Mentions of patents, papers, companies and websites were removed from the answers first, so that they would not reveal the source. A first attempt missed many of them, mostly in web search answers. Those answers were cleaned and judged again; the old verdicts are in the repository and lead to the same conclusion.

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
| Patents vs web search* | 12 | 23 | 24 | 0.09 |
| Both vs web search* | 25 | 19 | 15 | 0.45 |
| No evidence vs patents | 24 | 13 | 23 | 0.10 |
| No evidence vs web search* | 12 | 23 | 24 | 0.09 |
| No evidence vs both | 22 | 22 | 16 | 1.00 |
| Web search vs web search (noise check)* | 12 | 21 | 26 | 0.16 |

\* 59 problems: source mentions could not be removed from the web search answers to one.

| By field | Batteries | Power electronics |
|---|---|---|
| Patents vs web search | 5-15 (p = 0.04) | 7-8 |
| Both vs web search | 11-10 | 14-9 |
| No evidence vs patents | 12-4 | 12-9 |
| No evidence vs web search | 6-11 | 6-12 |
| No evidence vs both | 9-13 | 13-9 |
| Web search vs web search (noise check) | 8-7 | 4-14 (p = 0.03) |

**The noise check failed in power electronics.** Two sets of web search answers, made in the same way, differed by 4-14. By the rule in the plan, the judging is too noisy to trust in that field on its own. With 12 comparisons by field, one or two such results can also be chance, and that goes for the 5-15 in batteries too.

**Does it depend on the field?** Two fields cannot tell. The difference between 5-15 and 7-8 can be chance (p = 0.28, Fisher's exact test). Web search helped about equally in both fields when compared with no evidence.

**Real solutions:** another judge checked whether an answer contained the core idea of the real patent. Of 120 answers per version, 27 did without evidence, 29 with patents, 30 with web search and 24 with both.

### The first judge

The first version of this page used Gemini 4 Hydrogen on the battery problems, with source mentions still in the answers. It preferred web search over patents 18-4 and over no evidence 19-3. With most source mentions removed, it still preferred web search over patents 16-4 on the 26 problems checked. It also got 60 of 60 in the test above, so web search may help a little with batteries. The panel agrees for batteries, but less clearly (15-5), and saw no difference in power electronics.

## Limits

- **The answers used a wrong contradiction matrix.** Up to 0.22.2, most of its cells differed from the published one. All four versions got the same principles, so the comparison was still fair, but the answers might differ with the right matrix.
- A small effect would not show up with 60 problems.
- 2,000 patents are a small part of those that match (about 115,000 and 54,000), and only abstracts were used.
- The problems come from patents and contain a clear conflict. Everyday problems may differ.
- Only the technical contradiction method was tested. Not tested: novelty checks with `evaluate()`, `discover`, `evolve`, and the effect of patents on the contradiction matrix.
