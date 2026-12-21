# ICD-11 suggestions for outpatient notes

The coder ranks up to three ICD-11 MMS codes per note. **Review each suggestion against the note.** A standalone `QF4Z` flags a case for manual coding. Even the top three can miss the correct code.

## Run

Put one JSON object per line in `in/notes.jsonl` with fields `id` and `text`. From the repository root run

```sh
mkdir -p out
docker compose build
docker compose run coder /in/notes.jsonl /out/predictions.jsonl
```

The coder saves each local prediction as it finishes. Nonempty notes with only a placeholder get priority for model calls. With `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, it can send notes to the provider for extraction and ranking. Use only authorised data. It honours `HTTPS_PROXY` and targets $0.70 and 50 minutes per run. Append `--no-llm` to stay offline.

## Evaluation

Sugen’s `score.py` gave the offline system **72.5/75** on the 60 dev notes. It matched 58 on the first choice and the same 58 in the top three. Dev notes informed the aliases and coding conventions.

On 218 synthetic notes, the offline score was **60.0/100**. The first choice matched 44/70 dev-style notes and 69/148 broader cases, including only 7/56 non-English notes. These examples also informed development. To reproduce this check and run the tests with Python 3.12, use

```sh
PYTHONPATH=src python3.12 -m icdcoder eval/heldout_notes.jsonl out/predictions.jsonl --no-llm
python3.12 scripts/heldout_score.py out/predictions.jsonl
PYTHONPATH=src python3.12 -m unittest discover -s tests
```

**I estimate about 60/100 on the hidden set.** I used the 218-note offline result as a rough proxy and assumed no gain from model calls. The hidden language mix is unknown. I tested this version offline only. A second synthetic set scored 55.3/100. [Decisions 26 and 27](DECISIONS.md) describe the checks and their limits.

## Data and review

I added definitions and 12,481 inclusion or cross-reference rows from the [WHO ICD-11 MMS 2026-01 release](https://icd.who.int/browse/2026-01/mms/en) (CC BY-ND 3.0 IGO), 403 manual aliases, 60 dev-derived conventions, 23,948 OpenAI embedding vectors and an AI-assisted glossary covering 189 conditions. Release hashes are in `data/who_provenance.json`.

ZCode, Claude Code and Codex assisted development. The first implementation always chose a leaf. Reviewing an AI-generated `MA12.Y` label showed that the note supported only `MA12`. The coder can now retain the parent when subtype evidence is missing. See [decision 17](DECISIONS.md).

The GitHub history groups earlier work. The supplied brief, dev notes and scorer remain separate.
