# ICD-11 suggestions for outpatient notes

This project proposes up to three ICD-11 MMS codes per outpatient note. It began as a take-home for Sugen. **Review every suggestion against the note.** A standalone `QF4Z` is a placeholder for manual coding. The correct code can be missing from all three suggestions.

## Run locally

Use Python 3.12. The runtime uses the standard library. From the repository root, try the included synthetic notes with model calls disabled.

```sh
mkdir -p out
PYTHONPATH=src python3.12 -m icdcoder eval/heldout_notes.jsonl out/predictions.jsonl --no-llm
python3.12 scripts/heldout_score.py out/predictions.jsonl
PYTHONPATH=src python3.12 -m unittest discover -s tests
```

For Docker, put one JSON object per line in `in/notes.jsonl` with an `id` and a `text` field. The following example uses the same synthetic inputs.

```sh
mkdir -p in out
cp -n eval/heldout_notes.jsonl in/notes.jsonl
docker compose build
docker compose run --rm coder /in/notes.jsonl /out/predictions.jsonl --no-llm
```

Each output line contains the input ID and a ranked `codes` array. The coder writes a complete local pass before requesting any model predictions. It checks explicit diagnoses, qualifiers, exclusions and family history. A multilingual glossary supports some non-English findings.

To enable paid calls, remove `--no-llm` and set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Notes can then be sent to the configured providers. Use only data you have permission to share. The client honours `HTTPS_PROXY` and rejects redirects. The default estimated budget is $0.70 per run, with a 50-minute time limit.

## Evaluation

The 218 synthetic notes in `eval/heldout_notes.jsonl` influenced development. On this version the offline score is **59.5/100**. The scorer weights the two groups separately.

| Group | Correct first | Correct in top three |
| --- | ---: | ---: |
| Dev-style, 70 | 44 | 46 |
| Generalisation, 148 | 66 | 75 |

Only 4 of 56 non-English notes in this set matched on the first choice. Performance on these examples cannot establish clinical reliability. Model-assisted results in the [decision log](DECISIONS.md) refer to earlier versions.

## Data and development

- [WHO ICD-11 MMS 2026-01](https://icd.who.int/browse/2026-01/mms/en), CC BY-ND 3.0 IGO. Release hashes are in `data/who_provenance.json`.
- The repository includes aliases, coding conventions, a 173-condition glossary and 23,948 precomputed embedding vectors for optional semantic retrieval.
- Sugen’s brief, dev notes and scorer are excluded. The public test suite uses synthetic inputs. The original development scripts `dev_eval.py` and `gen_eval.py` expect separate dev data.

ZCode, Claude Code and Codex assisted development. One early implementation always selected a leaf code. An evaluation case exposed the error when a parent had no unspecified child. See decision 17.
