# Do semiconductor examples improve the Su-Field ideas?

Written on 2026-12-24, before any problem or answer.

The 76 standard solutions are general. This test adds one short semiconductor example to each (`examples.json`), both in the list from which the model chooses and in the description that the solution step gets. The standards themselves stay the same.

- **Problems:** 20 new Su-Field problems from semiconductor design, manufacturing, packaging, test and power electronics, written by Claude Sonnet 5.6, which knows neither the standards nor the examples here.
- **Versions:** `plain` is the published list without examples, `examples` is the same list with them. One answer for each problem and version, with the default model and without patents.
- **Judges and measures:** as in `../quality-test`: the inventive ideas are rewritten to the same length without TRIZ terms, and three AI judges compare them in both orders for usefulness and novelty.
- **Decision:** the examples are added to triz-ai, as an option, only if they clearly win in usefulness or novelty (p < 0.05) and do not clearly lose in the other. Otherwise they are not added.
- **No tuning:** one run, and the examples are not changed after it.
- **Limit:** $1. 20 pairs show only large differences: about 15 wins to 5 are needed.
