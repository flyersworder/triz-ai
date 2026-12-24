# Patents or web search: the experiment

Scripts and data behind [`docs/patents-vs-web-search.md`](../../docs/patents-vs-web-search.md). The rules are in [`plan.md`](plan.md), including what was added later and when.

## Check the results

This recomputes every number on that page from the saved files. It calls no model and needs no API key:

```bash
uv sync --all-extras
uv run python experiments/evidence-test/report.py
```

In its output, "left" is the first version of a pair and "right" the second. A = no evidence, B = patents, C = web search, D = both.

## Files

`battery/` and `power/` (power electronics) hold one field each.

| File | Content |
|---|---|
| `questions.json` | the 30 problems, each with the real patent and its solution |
| `sources.sql`, `patents.txt` | the BigQuery query for the patent database, and the 2,000 patents it returned |
| `evidence.json` | contradiction, principles, patents and web pages for each problem |
| `answers.json` | all 300 answers |
| `answers-clean.json` | the same answers without source mentions, as the panel saw them. In `power/`, five are `null`: they could not be cleaned and are left out |
| `panel.json` | every verdict of the three judges |
| `panel-first.json`, `answers-clean-first.json` | the verdicts before the correction in `plan.md`, and the texts that still named a source |
| `verdicts.json`, `recheck.json` | battery only: verdicts of the first judge, and its check without source mentions |
| `match.json` | power electronics only: comparison with the real solutions (for batteries, it is in `verdicts.json`) |
| `flaws*.json`, `probe*.json` | battery only: answers with planted errors, and how each judge candidate did on them |
| `drafts.json` | power electronics only: all 90 drafted problems and the checks on them |

## Run it again

Results will differ, because models and web search change, and the embedding service does not return exactly the same numbers twice. It needs `OPENROUTER_API_KEY` in `.env` and costs about $15. The steps only add what is missing, so if one stops, run it again. To start from zero, first delete the field's `answers*.json`, `panel*.json`, `match.json` and `web-all.json`. Set the field first, for example `export EVIDENCE_FOLDER=power EVIDENCE_FIELD="power electronics"`; the default is batteries.

1. Run `sources.sql` in BigQuery (about 255 GB scanned) and save the database patents as `patents.json`. Then run `load_patents.py`.
2. Save the patent pages linked in `questions.json` as `pages/US<number>A1.html`. Then run `collect_web.py`.
3. Run `run.py evidence`, then `run.py answers`.
4. Run `panel.py` and `match.py`.

Other scripts: `draft.py` and `select_questions.py` made the power electronics problems. `check_questions.py` checked the battery problems. `flaws.py`, `probe.py` and `probe_hard.py` tested the judges. `run.py judge`, `score.py` and `recheck.py` are the first round.

## What is not here

- **Texts of the web pages.** They belong to their publishers. `evidence.json` has each link, and the length and SHA-256 of the text that was used. The exact prompts for versions C and D can therefore not be rebuilt from this folder alone.
- **The patent databases.** They can be rebuilt with step 1.
- **The web results that were removed** because they showed the source patent: 13 for batteries, 4 for power electronics.
- **A human check.** The plan has one, but no one with knowledge of the field was available. The test of the judges replaced it.

## Who did what

Claude Code designed and ran the experiment and wrote the battery problems. Claude Sonnet 5.6 drafted the power electronics problems and planted the errors. DeepSeek V4.1 Flash, the default model of triz-ai, wrote the answers. No Claude model judged them. After the runs, the scripts were formatted, their file paths changed, and errors that a code review found were fixed: failed searches and judge calls no longer go unnoticed or lose results. None of this affected the saved runs. The prompts are as they were used.
