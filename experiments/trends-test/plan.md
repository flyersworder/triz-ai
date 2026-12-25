# Better stages for the trends, and a trend about flows

Written on 2026-12-24, before any answer.

## Versions

| Version | Trends |
|---|---|
| old | the 8 trends of 0.24.1 |
| stages | the same 8, with the stages of 4, 5, 7 and 8 corrected after published sequences |
| flow | like stages, plus a ninth trend: better flows of energy, material and information |

The versions are in `trends-*.json`. The texts are our own.

## Sources

- **Stages:** [Mann's trends, as listed by Nakagawa](https://www.osaka-gu.ac.jp/php/nakagawa/TRIZ/eTRIZ/electures/eTRIZSol0209/eTrendsMann0303.html), and a [chapter on agricultural technology](https://cdn.intechopen.com/pdfs/57628.pdf) for dynamism and human involvement.
- **Flow trend:** the four parts are in an [overview by TRIZ Consulting](https://www.triz-consulting.de/wp-content/uploads/2020/03/Trends_der_Evolution_technischer_Systeme_Trends_of_Engineering_System_Evolution_TESE.pdf). Some examples come only from search summaries of the MATRIZ wiki, which blocks automated access. The stages are Mann's sequence for energy conversions, applied here to material and information too.
- **Against a flow trend:** [Zlotin and Zusman](https://www.metodolog.ru/triz-journal/archives/2006/09/04.pdf) left out Altshuller's law of energy flow. They saw it as a condition for a system to exist, and had found cases that contradict it.

## Test

- **Problems:** 20 for the trends method: the 10 of `../quality-test`, and 10 new ones written by the same model with the same instructions in other fields. The writer is not told about flows.
- **Answers:** one for each problem and version, with the default model and without patents.
- **Judges and measures:** as in `../quality-test`: the inventive ideas are rewritten to the same length without TRIZ terms, and three AI judges compare them in both orders for usefulness and novelty.
- **Two separate comparisons:** stages against old, and flow against stages.

## Decisions

- **Stages:** used, because they correct something, unless they clearly lose in usefulness or novelty (p < 0.05).
- **Flow trend:** added only if it clearly wins in usefulness or novelty (p < 0.05) and does not clearly lose in the other. Otherwise it is left out.
- 20 pairs show only large differences, such as 15 to 5. How often the flow trend was chosen is reported too, because it cannot help otherwise.
- **Limit:** $1 for everything.

## Results

20 problems, majority of three judges. p is from a two-sided sign test.

| Comparison | Measure | First won | Second won | Ties | p |
|---|---|---|---|---|---|
| stages vs old | Usefulness | 9 | 6 | 5 | 0.61 |
| stages vs old | Novelty | 8 | 5 | 7 | 0.58 |
| flow vs stages | Usefulness | 6 | 6 | 8 | 1.00 |
| flow vs stages | Novelty | 5 | 14 | 1 | 0.06 |

- **Stages: used.** They did not clearly lose. The small lead can be chance.
- **Flow trend: left out.** It did not clearly win. All three judges found the ideas less novel with it, although that can still be chance.
- The flow trend was chosen for 4 of 20 problems (11, 14, 18 and 20). For the others, the two versions differ only by the longer prompt and by chance, so most of the difference in novelty does not come from using the trend.
- With the old stages, dynamism was chosen for 10 of 20 problems, with the new ones for 4. The choice also varies between runs, and there was only one run per version.
- The time did not clearly change (median 68, 72 and 80 seconds). All judges are AI models.

**Cost:** $0.62, with the new problems.

**Changed after the test:** the prompt contains the names of the stages, but not their descriptions. So the new description of the last coordination stage never reached the model, and the test says nothing about it. The use of pauses is now in the description of the trend, which does reach the model. The test was not repeated for this half sentence. `trends-stages.json` is the tested version.
