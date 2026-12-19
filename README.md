# ICD-11 coding of outpatient notes

Take-home for Sugen.  `git clone jeetraj.bundle repo`.  `DECISIONS.md` has 22 entries kept as the work happened.

## Run it

```
docker compose run coder /in/notes.jsonl /out/predictions.jsonl
```

Standard library only, so the image builds without PyPI.  With `OPENAI_API_KEY` in the environment (and `HTTPS_PROXY` where the network needs one), each note gets two small calls to `gpt-6-luna`: one extracts the clinician's conclusion in English, one chooses between candidate codes.  Without a key a lexical coder answers every note.  A lexical answer is written for every note before the first call, and every call is costed before it is made.

From a clean clone of the bundle, that command did 300 notes in 374 seconds for $0.26 (limits: 60 minutes, US$1), and 48 seconds with no key.  Every id answered, no invalid code, also with the key routed through an HTTPS proxy.

## Scores

| | score.py | top-1 | top-3 |
|---|---|---|---|
| dev, no key | 70.8 / 75 | 0.93 | 0.97 |
| dev, with key, each note's own example left out | **73.3 / 75** | 0.97 | 1.00 |
| dev, with key, all 60 examples (in-sample) | 75.0 / 75 | 1.00 | 1.00 |
| held-out, 218 notes, with key | **91.4 / 100** | 0.88 | 0.92 |

Dev built the system, so its score is in-sample.  **My estimate for the hidden set is 82 to 91 out of 100**, from 218 notes written after the system existed: 70 in the dev styles at East African clinics, 69 across every chapter in other settings, 56 in fourteen languages, 23 that stop at a category with no "unspecified" child.  With a key the system gets 91 % top-1 on the dev-like group and on the non-English notes; without one, 47 % and 7 %.  Three late decisions were made on its dev-like group, so 91.4 is a validation score; the low end is the same answers scored strictly on 37 notes whose label I judged ambiguous.

## Data added

- **WHO ICD-11 MMS 2026-01 release files** (icdcdn.who.int, CC BY-ND 3.0 IGO): 12,483 inclusion terms copied verbatim as aliases, and the definitions used in prompts and label checks.  Hashes in `data/who_provenance.json`.
- **369 hand-written aliases** for clinic shorthand ("DVT", "URTI"), written while reading the dev notes, so they flatter the dev score.
- **`data/conventions.jsonl`**: 60 phrase-to-code rows from the dev labels, shown to the model as "how these clinics code".
- **`eval/`**: the held-out notes, written by `gpt-6-luna` from codes the dev set never used.  Evaluation only; the coder never reads them.
- No patient data.  The API key never enters the repository.  The brief, the dev notes and the scorer are Sugen's and are not included.

## Evaluation beyond the 60 dev notes

Generated labels are only as good as their writer, so `scripts/check_eval.py` has a second model call re-read every note with the target and its siblings in view, without seeing the coder's answer; `eval/rulings.json` records my ruling on every note it doubted (37 relabelled, 12 dropped, 27 kept).  `scripts/candidate_recall.py` splits misses into retrieval and choice (the right code is in the candidate list for 96 % of notes).  `scripts/rehearse.sh` clones a bundle and runs the graded command, optionally through `scripts/tiny_proxy.py`.  76 unit tests cover the failure paths against a fake endpoint.

## Where my AI tooling was wrong and I caught it

An AI agent (ZCode, GLM-5.4) did most of the typing and ran the experiments at my direction.  Early on it fixed a rule from the dev data: "the coder never emits a parent code, because every dev label is a leaf".  That is wrong for 207 categories which have children but no "unspecified" one (`RA01 COVID-19`, `5B81.0 Obesity due to energy imbalance`): for a note with no detail the category itself is the most specific code it supports, and the coder was inventing a child.  Dev could not show it.  The label check on the held-out set did: the verifier answered `MA12` for a note the generator had labelled "other specified", and looking up that family exposed the rule (`DECISIONS.md` entry 17).

## Hours

About 3 hours 45 minutes of wall-clock from first commit to last (19 Dec 2026, 19:57 to 23:40 IST), with the agent doing most of the typing in that session.
