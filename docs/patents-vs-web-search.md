# Patents or web search: which evidence helps `analyze`?

Tested on 2026-12-23 with triz-ai 0.22.0 and its default models. The versions, measures and decision rule were written down before the full run.

**Result:** web search made the suggestions more useful. A database of 2,000 patents did not, either on its own or added to web search.

## Method

- **Problems:** 30 battery problems, each written from a real patent, without giving away its solution.
- **Versions:** the same contradiction, TRIZ principles, prompt and model for every version. Only the evidence changed: none, patents, web search, or half of each. Two answers per version.
- **Patents:** 2,000 random US battery patents filed 2005-2023, found with triz-ai's own search.
- **Web search:** Parallel, through OpenRouter.
- **Equal amounts:** up to four items per answer, up to 700 characters each.
- **No giveaways:** the patent behind each problem and its family were left out of the database. Web results that showed it were removed, for 6 of the 30 problems.
- **Judging:** a model from another company (Gemini 4 Hydrogen) picked the more useful answer without being told the source. Every pair was judged in both orders.

## Results

Problems won, out of 30. p is from a two-sided sign test.

| Comparison | First won | Second won | Tie | p |
|---|---|---|---|---|
| Patents vs web search | 4 | **18** | 8 | 0.004 |
| Both vs web search | 9 | 13 | 8 | 0.52 |
| No evidence vs patents | 10 | 9 | 11 | 1.00 |
| No evidence vs web search | 3 | **19** | 8 | 0.001 |
| No evidence vs both | 8 | 14 | 8 | 0.29 |
| Web search vs web search (noise check) | 10 | 7 | 13 | 0.63 |

The judge also checked whether an answer contained the core idea of the real patent. All versions did about equally well: 13 of 60 answers without evidence, 14 with patents, 16 with web search, 13 with both.

### Check without source mentions

Many answers mentioned their sources, so the judge could sometimes tell them apart. We removed these mentions and judged patents against web search again. This check was added after the first result. It covers 26 problems, because some answers could not be cleaned reliably.

| Judge | Patents won | Web search won | Tie | p |
|---|---|---|---|---|
| Gemini 4 Hydrogen | 4 | 16 | 6 | 0.012 |
| GPT-6.2 Sol | 5 | 11 | 10 | 0.21 |

The second judge leaned the same way, but its result could be chance.

## Limits

- Battery problems only. Other fields may differ.
- 2,000 patents are a small part of the roughly 115,000 that match, and only abstracts were used.
- The judges were AI models. No person has checked their choices yet.
- "More useful" is the judges' opinion, not a measured engineering outcome.
- Only the technical contradiction method was tested. Not tested: `--deep`, novelty checks with `evaluate()`, `discover`, `evolve`, and the effect of patents on the contradiction matrix.
