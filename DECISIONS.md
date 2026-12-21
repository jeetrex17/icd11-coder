# DECISIONS.md

Times are IST (UTC+5:30). ZCode (GLM-5.4) wrote most of the initial code
and ran the early experiments at my direction. Claude Code and Codex also assisted.

## Reading the history

This bundle contains the GitHub branch only. On 20 December I grouped
the earlier development work into four public commits by component. The
original incremental commits are absent. This means the public history
cannot show when each early change landed alongside its decision.

The dates in entries 1–22 are from the development log, first published in
`2ad2626`. Their **Public snapshot** references below identify where to
inspect the corresponding files in this history. Several iterations share
one snapshot, so a checkout there may already include later revisions.

| Commit | Contents |
| --- | --- |
| `bc2af26` | ICD-11 hierarchy, WHO data, aliases and local coding |
| `fb42883` | Model selection, budget, CLI and Docker |
| `7c4b621` | Initial tests and fake endpoint |
| `2ad2626` | Synthetic evaluation, scripts and initial documentation |
| `f4f8e49`, `49bf167`, `b72de6d` | Request handling, ranking and diagnosis matching |
| `73b27c9` | Public setup, test fixtures and entries 23–25 |
| `8108af5` | Evaluation summary and history map |
| `6e37cee` | Multilingual fallback, model queue and entry 26 |

Earlier scores describe the versions tested at the time. The README reports
the current offline results. The supplied dev notes and scorer are separate.

---

## 1. Runtime has zero third-party dependencies — 19 Dec 2026, 19:30

**Public snapshot** `bc2af26`

**Decision.** The image runs on the standard library only.  Model calls go
through a small `urllib` client that reads `HTTPS_PROXY` from the environment
(urllib does this by default, like the official SDKs).

**Options.** (a) `pip install openai anthropic` in the Dockerfile; (b) vendor
the wheels in the repo; (c) stdlib only.

**What settled it.** The brief: "If the image does not build from a clean
clone, we reject the submission without review."  (a) puts a PyPI fetch on
the critical path on a box I never see; (b) adds ~15 MB to a bundle that has
to fit in an email attachment.  (c) removes the failure mode.  Both APIs are
plain JSON over HTTPS, so the SDKs buy little.

**Revisit.** If the proxy at grading time does anything urllib mishandles
(the brief only promises the SDKs work), I would vendor the SDKs instead.

## 2. The hierarchy is derived from the code string — 19 Dec 2026, 19:38

**Public snapshot** `bc2af26`

**Decision.** `mms.py` derives parent/child links by stripping the last
character of a code (`CA23.30` -> `CA23.3` -> `CA23`; `1A03.0` -> `1A03`).

**What settled it.** The derived tree agrees with the file's own `leaf` flag
on all 18,375 rows, in both directions.

**Caught by my own tooling.** My first analysis used *dotted*-prefix parents,
which put `1A36.00` under `1A36` instead of `1A36.0`.  A consistency check
against the `leaf` flag reported 955 mismatches and exposed the mistake
before any code depended on it.

**Revisit.** Nothing: the check that settled it is a test now (`tests/test_mms.py`).

## 3. The coder never emits a code that has children — 19 Dec 2026, 19:45

**Public snapshot** `bc2af26`

**Decision.** Predictions are always leaves.  Inside a subtree the coder picks
between "the note pins down a more specific child" and "it does not, so use
the unspecified one" (`MMS.default_leaf`: the Z child, else a child titled
"unspecified/uncomplicated/without specification", else first child).

**What settled it.** All 61 gold codes in the dev set are leaves, and the
brief says "a parent code does not count when a child fits, and an
unspecified (.Z) code is right when the note does not give the detail."

**Saw.** `FA25` (Gout) has no `.Z` child of its own; the unspecified path runs
through `FA25.2` "Gout without specification whether primary or secondary" to
`FA25.2Z`.  A first version that only looked for `.Z` children fell back to
"first child" (`FA25.0`, primary gout) and got dev-033 wrong.

**Revisit.** Revisited in entry 17: a category with no "unspecified" child is its own answer.

## 4. Local ranking: BM25 over titles + phrase bonus — 19 Dec 2026, 19:55

**Public snapshot** `bc2af26`

**Decision.** No-key path ranks whole subtrees by BM25 where every code's
document is its title plus (attenuated) its ancestors' titles, plus a bonus
when a title phrase occurs in the note in sequence.  The note is read clause
by clause: assessment/diagnosis sentences weigh up to 3x, negated terms are
dropped, "?malaria"-style differentials are kept at 0.3x, filler words
(doses, times, "days") are dropped.

**Options.** Embeddings (a small sentence-transformer in the image);
learned ranker; pure lexical.

**What settled it.** Measured on dev, no-key path:

| version | top-1 | top-3 | gold subtree in top-10 |
|---|---|---|---|
| titles only, summed term weights | 0.133 | 0.267 | 0.50 |
| + phrase bonus, max-context weights, note stopwords | 0.250 | 0.383 | 0.67 |

The jump came from one failure: "days" (mentioned three times, summed weight
3.3) has IDF 8.1 over *titles* and outranked a literal "acute tonsillitis"
match.  Embeddings would need a model download at build time (entry 1) and
18K precomputed vectors; with the LLM path doing the final pick, recall of
the right subtree matters more than lexical precision, so I put the effort
into synonyms instead (entries 5 and 7).

**Revisit.** Note-side IDF from a larger note corpus instead of the
hand-written stopword lists, once there are more than 60 notes to count over.

## 5. Extra ICD-11 data: WHO's release files, parsed from the print PDF — 19 Dec 2026, 20:08

**Public snapshot** `bc2af26`

**Decision.** Ship WHO's own 2026-01 release data under `data/`: the
"Simple Tabulation" file (chapters, blocks, parents) and the print PDF
(definitions, inclusion terms, exclusion terms with the code each one is
"coded elsewhere").  `scripts/fetch_who.sh` downloads; `scripts/build_who_data.py`
parses; the SHA-256 of both inputs is in `data/who_provenance.json`.

**Options.** The ICD API (needs an account I don't have); scraping the
browser; the print PDF; nothing.

**What settled it.** The browser page links the files publicly from
icdcdn.who.int, for exactly the 2026-01 release the scorer uses.  The parser
yields 6,552 definitions, 1,348 inclusion terms and 11,135 terms with target
codes ("Frozen shoulder" -> FB53.0, "amoebic dysentery" -> 1A36.00).

**Measured.** Local path with vs. without the WHO aliases: top-1 0.250 ->
0.283, gold subtree in top-10 0.67 -> 0.72.  Small, because ICD-11 keeps most
synonyms in the browser, not in print.

**Caught by counting.** Two parser bugs: a wrapped-title loop without a
`break` swallowed the rest of the file (849 of 18,375 codes seen), and a
missing `nonlocal` dropped most inclusion terms (420 of 1,348).

**Revisit.** The ICD API would add the full index terms ("jiggers" ->
Tungiasis); it needs a registered client id/secret.

## 6. Who the patient is rules codes out — 19 Dec 2026, 20:17

**Public snapshot** `bc2af26`

**Decision.** `patient.py` reads age, sex and pregnancy from the note and
multiplies a code's score by ~0 when its titles cannot fit: an adult with a
congenital/newborn code, a male with a vaginal one, a non-pregnant patient
with an obstetric one.  It also fixes two bugs of mine in the specificity
rule: it counted matches on the subtree's *root* title (so "knee" made every
osteoarthritis-of-knee leaf look "specific"), and the tokenizer dropped
digits, so "clinical stage 1" could never be told from "stage 4".

**What settled it.** Failure cases: dev-001 "28M boda rider" -> KA64.20
"Congenital falciparum malaria"; dev-011 (HIV stage 1) -> "stage 4 associated
with tuberculosis" on a tie; dev-023 -> primary OA on the word "knee".
Measured: top-1 0.283 -> 0.350, top-3 0.400 -> 0.467.

**Caught by checking, not by the score.** The first version *raised* the
score while misreading most notes: "28M" came out as age 1 (there is no word
boundary between a digit and a letter), durations like "x2yrs" and "6 months
ago" were read as ages, "24F" gave no sex.  The score went up from the
specificity fixes alone.  A printout of all 60 parsed patients showed it.

**Revisit.** The patterns are English-first; entry 22 lists what the tests still found in it.

## 7. A hand-written alias file for clinical shorthand — 19 Dec 2026, 20:21

**Public snapshot** `bc2af26`

**Decision.** `data/aliases/manual.jsonl`: 369 entries mapping what notes
actually say to the code list (UTI, T2DM, GORD, PID, jiggers, bilharzia,
thrush, frozen shoulder, SAM ...), each validated against the release.

**What settled it.** Measured: top-1 0.350 -> 0.600, top-3 0.467 -> 0.633,
gold subtree in top-10 0.73 -> 0.90.  The official `score.py` agrees:
45.8 / 75 with no key at all.

**Caveat I want on record.** I wrote the list while looking at dev-set
misses, so that number is optimistic.  The entries are generic clinical
synonyms, not note-specific patches, but the honest estimate needs held-out
notes and aliases generated without looking at the dev set.

**Revisit.** Generate aliases for all 18K codes with a cheap model instead
(needs the API key), and keep the manual file only for regional slang.

## 8. Naming evidence is not the same as word overlap — 19 Dec 2026, 20:24

**Public snapshot** `bc2af26`

**Decision.** The index keeps two scores apart.  *Naming* evidence: a full
title or alias of a code, or of one of its ancestors, occurs in the note
("asthma" -> ``CA23``).  *Supporting* evidence: everything else (single
words, partial phrases).  A code's score is naming + 0.3 x supporting.

**What settled it.** A regression from entry 7: dev-003 "This is an asthma
attack, moderate" went to ``9C61.17`` "Condition after acute angle-closure
glaucoma attack" because "attack" and "after" are rare in *titles* (IDF 6.6
and 5.9) and sit in a diagnosis sentence (weight 3.0), while "asthma" matched
one word of ``CA23.30``.  No stopword list fixes that in general; requiring
the note to *name* the condition does.  Measured: top-1 0.600 -> 0.717,
top-3 0.633 -> 0.817, gold subtree in top-3 0.80 -> 0.97.

**Revisit.** Supporting evidence at 0.3 is a guess; it should be tuned on
held-out notes, not on the 60.

## 9. Which leaf inside a subtree: own evidence plus the detail it adds — 19 Dec 2026, 20:26

**Public snapshot** `bc2af26`

**Decision.** Inside a subtree, a leaf is chosen over the unspecified one
only if its *own* naming evidence + 0.3 x own supporting evidence + 0.5 x
specificity beats the default by 5%.  Naming evidence now flows down the
tree undiluted for *subtree ranking* (so "DVT" -> ``BD71`` -> ``BD71.4`` is
not halved on the way), while the leaf choice uses each leaf's own evidence.

**What settled it.** Dev-040 said "acute vaginitis", a full-title match for
``GA02.0``, and still lost to ``GA02.3`` "Genital ulcer disease of vagina"
because leaf choice looked at specificity alone.  Dev-045 ("Imp: provoked L
leg DVT") lost to "Pitting oedema" because the alias on the parent was
halved before reaching ``BD71.4``.  Measured: top-1 0.717 -> 0.750, top-3
0.817 -> 0.883; official `score.py`: 59.6 / 75 with no key.

**Bug caught by reading misses.** Specificity subtracted the ancestors'
title *and alias* terms.  My own alias "impaired fasting glucose" on the
parent ``5A40`` made ``5A40.0`` "Impaired fasting glucose" look like it added
nothing over its siblings, so dev-054 fell back to the unspecified leaf.
Now only title words count as inherited.

**Revisit.** Superseded in part by entries 10 and 17 (sibling share, detail in the same sentence, minimum evidence).

## 10. Which leaf: only evidence that tells siblings apart — 19 Dec 2026, 20:40

**Public snapshot** `bc2af26`

**Decision.** Inside a subtree, a leaf beats the unspecified one only on
*evidence that distinguishes it*: the note names it (a full title or alias),
or it adds a word the note supplies and no ancestor or most siblings have.
Plain word overlap no longer counts, because the unspecified leaf shares
those words.  "Unspecified" is taken relative to the deepest level the note
actually names: a note that says "atrial fibrillation" is at ``BC81.3``, so
its unspecified leaf is ``BC81.3Z``, not ``BC81.Z``.

**What settled it.** I re-ran the committed version against my working copy
after a refactor and the score had moved from 0.750 to 0.733.  Three bugs
were hiding behind the old number:

* an operator-precedence slip, `a | b - c` for `(a | b) - c`, meant
  inherited title words were never subtracted from a code's distinguishing
  terms -- the old score was right by a tie-break accident;
* "most siblings" had to mean *60% of siblings*, not all: one sibling that
  spells out "Human immunodeficiency virus" where the others say "HIV" made
  "HIV" look like a distinguishing term for every HIV stage;
* phrase matches in *different clauses* were treated as overlapping, so a
  match early in a note silently cancelled the same code's match in the
  assessment (dev-045's "DVT" was thrown away).

**Revisit.** The 60% share is a judgement call with one example behind it.

## 11. Antonyms and the unspecified branch break ties — 19 Dec 2026, 20:45

**Public snapshot** `bc2af26`

**Decision.** A leaf whose added word has an antonym affirmed in the note is
not supported ("Chronic cervical lymphadenitis" against a note that says
"acute").  Leaves with equal evidence resolve toward the unspecified branch:
"asthma attack" names CA23.00, CA23.10 and CA23.30 alike and the note says
nothing about allergy, so CA23.30.

**What settled it.** Dev-058 chose chronic over acute lymphadenitis because
"cervical" matched; dev-003 chose *allergic* asthma with exacerbation.
Measured: top-1 0.800 -> 0.850.

**Revisit.** The antonym list is hand-made and small.  A wrong tie-break costs a top-1, so it deserves a pass over the held-out misses.

## 12. Facts the note implies: blood pressure, diabetes treatment, "controlled" — 19 Dec 2026, 20:55

**Public snapshot** `bc2af26`

**Decision.** Three small rules read off the note when retrieval has already
brought the family up.  BP readings with both numbers high name
"Combined diastolic and systolic hypertension" (systolic only -> BA00.2,
diastolic only -> BA00.1).  A low sugar in a patient on diabetes treatment
names "Hypoglycaemia in the context of diabetes mellitus" (5A21, not 5A41).
A comorbidity the clinician marks "controlled" or "stable" is background
and weighs 0.3x.  Also: a residual leaf titled like its parent ("Allergic
contact dermatitis, unspecified") no longer counts as *named* by a note that
says "allergic contact dermatitis".

**Measured.** `score.py`: 70.0 / 75 with no key (top-1 0.917, top-3 0.967);
the gold subtree is in the top three candidates for all 60 notes, which is
what the model path needs from retrieval.

**Caveat, again and louder.** Every rule in entries 7 to 12 was triggered by
a dev-set miss.  They are written as general rules and each has a stated
mechanism, but 70.0 is an in-sample number.  The held-out estimate has to
come from notes I have not seen (entry 16; measured in entry 21).

**Revisit.** Each of these rules is one clinic's habit written down.  The
held-out notes (entry 21) are the only evidence that they generalise, and
entry 22 corrected the blood-pressure reader they depend on.

## 13. Model path measured for the first time; a reasoning-token bug — 19 Dec 2026, 21:49

**Public snapshot** `fb42883`

**Decision.** Two calls per note on the cheapest current model, OpenAI
`gpt-6-luna`: an extraction call (any language -> English clinical phrases
and the facts that pick a specific code, which drive retrieval a second
time), then a selection call over a nested candidate list with the clinic
conventions sheet.  Reasoning effort "low" on both.

**What settled it.** Dev set, with each note's own example left out of the
conventions sheet:

| run | score.py | notes that fell back to the lexical answer | cost / 60 notes |
|---|---|---|---|
| first run | 72.1 / 75 | 15 of 60 | $0.038 |
| empty-reply fix, effort none/low | 73.3 / 75 | 0 | $0.035 |
| empty-reply fix, effort low/low | 74.2 / 75 | 0 | $0.044 |

**Bug caught on the first real run.** A quarter of the notes came back with
"no JSON object in reply".  `gpt-6-luna` is a reasoning model and its
thinking tokens count against the output cap: I had set 180, the model spent
all 180 thinking and returned an empty string (`finish_reason: length`).
Now an empty reply is retried at four times the cap (thinking tokens are
billed either way), and the caps are 1500 and 2000.  Had this surfaced only
on the grading box it would have quietly cost a quarter of the model path.

**Cost and time.** $0.00073 and 5.9 s per note at 8 workers -> about $0.22
and 4 minutes for 300 notes, against a US$1 / 60 minute budget.

**Revisit.** Dev cannot separate models any more (one miss left, dev-033,
where the model chose "primary gout" over the clinic's "gout, unspecified").
Model choice has to be settled on held-out notes (entries 19 and 20).

## 14. The model lineup moved; prices are data, not memory — 19 Dec 2026, 21:40

**Public snapshot** `fb42883`

**Decision.** The model chain is probed at run time and the first model that
answers is used; prices live in a table in `llm.py`, taken from
developers.openai.com on 19 Dec 2026.  Chain: `gpt-6-luna` ($0.10 / $0.50
per M), `gpt-5.4-nano` ($0.20 / $1.25), `gpt-4.1-mini` ($0.40 / $1.60),
`gpt-4o-mini`, then Anthropic Haiku.

**What settled it.** The models I had coded from memory, `gpt-5-nano` and
`gpt-4.1-nano`, are no longer in `GET /v1/models` for this key.  A key
shorter than 20 characters (the placeholder in my `.env`) now counts as no
key at all.

**Revisit.** Names and prices will move again before the graded run.  The chain is probed at run time, so a vanished model costs one probe.

## 15. A spend ledger with a hard cap — 19 Dec 2026, 21:35

**Public snapshot** `fb42883`

**Decision.** Development spending is capped at US$2 in total.  Every run
appends its API-reported spend to `runs/spend.jsonl`; `scripts/spend.py`
prints the total against the cap.  Planned: ~$0.40 measuring on dev,
~$0.30 comparing models, ~$0.50 generated aliases, ~$0.40 held-out notes.

**Revisit.** Final spend $1.61 of the $2; the ledger (`runs/spend.jsonl`) is not in the repo.

## 16. A held-out set, written from codes the dev set never used — 19 Dec 2026, 22:20

**Public snapshot** `2ad2626`

**Decision.** 195 evaluation notes that no rule in the system was tuned on,
in `eval/heldout_notes.jsonl`, each written *from* a target code so the
label is known by construction: 70 dev-like (three dev styles, East African
clinics, primary-care chapters), 69 across every chapter in settings the dev
set lacks (triage note, referral letter, telehealth chat, discharge summary,
nursing note ...), 56 in fourteen languages.

**What it cost.** $0.06 to write (gpt-6-luna, 200 calls), $0.03 to check.

**Options.** (a) Keep tuning on dev; (b) split the 60 dev notes; (c) write
new notes from codes.  (a) is what I had been doing and the dev score had
stopped moving for reasons unrelated to hidden-set performance; (b) leaves
48 notes to learn from; (c) gives any size I want, and lets me sample slice B
(chapters and languages the dev set does not contain).

**What the first measurement showed.** The no-key path scores 70.0 / 75 on
dev and 46 % top-1 on held-out dev-like notes.  Dev is in-sample for every
hand-written alias and for the rules themselves (entries 7 and 12 said so;
now it is measured).  On the non-English notes the no-key path gets 4 of 56:
it cannot read them.  The gold family is not even among the retrieved
subtrees for 35 % of held-out notes (on dev: 0 %).

**Where my own generator was wrong, and how I caught it.** The gold is only
as good as the writer, so `scripts/check_eval.py` re-reads every note with
an independent verifier call that sees the note, the target and its
siblings, and never sees what the coder answered.  It flagged 67 of 200.
Two real faults:

* 42 notes were written from "other specified" (.Y) targets.  My prompt told
  the writer not to state any sibling detail, which is exactly what makes a
  note *unspecified*: the notes say "a variant not further classified" and
  the right code is the .Z sibling, or the parent where the family has no
  unspecified child.  37 relabelled, 4 dropped (the family has no
  unspecified code at all), 1 kept (it names an imaging finding that has no
  code of its own).
* Three notes came out empty on a whitespace word count.  They were Chinese;
  the count now counts characters for scripts without spaces.

Everything else the verifier flagged was the verifier: three "leaf problem"
notes where it was overruled or the flag rule was too strict for residual
leaves.  Every change to a label is in `eval/rulings.json` with the reason.

**Revisit.** The set over-represents residual codes (33 % of the dev-like
group is "unspecified", against 23 % on dev) and has one true "other
specified" label.  It was written by the same model family that does the
coding, so phrasing may be easier for that model than real notes would be.

## 17. Revisiting entry 3: a category with no "unspecified" child is its own answer — 19 Dec 2026, 22:35

**Public snapshot** `bc2af26`

**Decision.** When a note names a category and gives none of the detail its
children need, the coder returns that category itself if it has no
"unspecified" child, instead of pushing down to an arbitrary child.  A child
whose title says so in words ("... , site unspecified") counts as the
unspecified child.  "Other specified" is never a default.

**What was wrong.** Entry 3 said the coder never emits a non-leaf, because
every dev gold is a leaf.  But 207 categories in the release have children
and no child that means "no further detail": `5B81.0 Obesity due to energy
imbalance` has only classes under it, `1B20.2 Leprosy reactions` only Type I
and Type II, `MA12` only "other specified".  For a note that says "leprosy
reaction, type not determined" the most specific supported code is `1B20.2`,
and every category in the file scores.  The old code returned `1B20.20`
(Type I), or `MA12.Y`.

**How it surfaced.** Not on dev.  The verifier on the held-out set answered
`MA12` for a note my generator had labelled `MA12.Y`, and looking up that
family showed it has no unspecified child.  Three spot checks on other
chapters then exposed three more faults the dev set never exercises, all
fixed in the same commit: a child titled like its parent plus a word the
tokenizer drops ("Type I leprosy reaction") counted as separately named; a
compound alias on a child ("leg DVT") leaked the parent's word into what
counts as distinguishing; and a distinguishing word far from the diagnosis
("Asthma." on one line, "night cough" on another) made it cough-variant
asthma.  Distinguishing words now count fully only in the clause that names
the diagnosis, at their un-discounted weight ("leg" ranks codes weakly but
is what tells lower-limb DVT from DVT).

**Measured.** Dev unchanged at 70.0 / 75.  Spot cases before -> after:
"leprosy reaction, type not yet determined" `1B20.20` -> `1B20.2`; "DVT"
`BD71.4` -> `BD71` with `BD71.4` kept for "DVT left leg"; "URTI" stays
`CA07.0`.

**Revisit.** The hidden set may never want a parent code.  If it does not,
this costs a top-1 on those notes and nothing else, because the best child
stays in the list.

## 18. "Stable HTN on amlodipine" is background, and the coder did not know it — 19 Dec 2026, 23:05

**Public snapshot** `bc2af26`

**Decision.** Every clause of a note is marked as background or not: a
history, medication or plan section; a cue such as "known", "stable on",
"controlled on", "background"; a plan sentence; unless the clause states a
diagnosis.  A code family the note mentions *only* in background clauses is
tagged, left out of the model's candidate list (unless it is all the note
has), and dropped from the model's answer.

**What was wrong.** The rule for stable comorbidities fired only when a
clause *ended* with "stable" or "controlled".  The most common wording, "Stable
HTN on amlodipine 5 mg daily", got the full weight of a diagnosis.  Every
held-out note carries that sentence, and on notes whose real diagnosis was
unusual the model's whole answer became `BA00.Z Essential hypertension,
unspecified`: three notes lost outright, 86 of 194 answers had it in a later
slot, and it pushed the right family out of the 220-code candidate list.

**What did not work.** Telling the model not to code stable comorbidities.
It was already in the prompt; I made it more explicit and the count stayed at
86.

**Measured.** The flag misfires on the gold family in 1 of 285 notes (dev plus
held-out); it was 2 before "near the diagnosis" was widened to unordered title
words and "referring X for assessment of Y" stopped counting as a plan.  Same
218 notes, run before and after the candidate-list cut: 87.1 -> 88.1, with the
category-level group going 0.78 -> 0.87 top-1.

**Revisit.** The cues are English only.  For a note in another language the
extraction stage still finds the main diagnosis, but a background family stays
in its candidate list.

## 19. Reasoning effort "high" on the selection step, because it is free — 19 Dec 2026, 23:12

**Public snapshot** `fb42883`

**Decision.** Effort `low` for extraction and `high` for selection.

**Measured.** The 70 dev-like held-out notes, everything else fixed:

| effort (extract/select) | top-1 | top-3 | $ per note | s per note |
|---|---|---|---|---|
| low / low | 61 | 64 | 0.00077 | 7.4 |
| low / medium | 63 | 64 | 0.00079 | 7.2 |
| low / high | 64 | 65 | 0.00082 | 7.7 |

**What it is worth.** Three notes on 70, and two runs of the *same*
settings flipped 8 of 194 answers (4 each way).  The step is not significant;
it was taken because it is in one direction and costs nothing, which leaves
the whole US$1 for the run.

**Revisit.** Nothing to gain here at this price; a larger held-out set
would be the way to settle it.

## 20. The cheapest model in the lineup is as good as the next one — 19 Dec 2026, 23:15

**Public snapshot** `fb42883`

**Decision.** `gpt-6-luna` stays first in the chain.

**Measured.** Same 70 notes, same prompt, effort low/high: `gpt-5.6-luna` 64
top-1 / 65 top-3 at $0.52 per 300 notes; `gpt-6-luna` 64 / 66 at $0.26.  The
models above those cost more than the whole graded budget for 300 notes at
two calls each.

**Revisit.** 70 notes cannot separate two models that close.  I did not try
`gpt-5.4-mini`: at about $0.004 a note it would use most of the US$1, and "a
call that would pass it is refused" would turn the tail of the run into
lexical answers.

## 21. Where the system stands on held-out notes, and what the number is worth — 19 Dec 2026, 23:18

**Public snapshot** `2ad2626`

**Measured.** `eval/heldout_notes.jsonl`, 218 notes, `gpt-6-luna`, effort
low/high, everything in this log:

| group | notes | no-key top-1 / top-3 | model top-1 / top-3 |
|---|---|---|---|
| dev-like clinics | 70 | 0.47 / 0.51 | 0.91 / 0.94 |
| every chapter, other settings | 69 | 0.51 / 0.64 | 0.84 / 0.88 |
| fourteen languages | 56 | 0.07 / 0.11 | 0.91 / 0.95 |
| category-level answers (entry 17) | 23 | 0.70 / 0.74 | 0.87 / 0.91 |

score.py arithmetic: **91.4 / 100** (slice A 69.3 / 75, slice B 22.1 / 25),
$0.0009 and 1.2 s of wall time per note at 8 workers.  On dev the model path
is 74.2 / 75 and the no-key path 70.8 / 75; dev is in-sample and I treat the
held-out number as the estimate.

**What the number is not.**

* 37 notes have two accepted codes (entry 16).  The model answers the "other
  specified" code first on 18 of them.  If the hidden labels accept only the
  unspecified code there, the dev-like group is 57 of 70, not 64.  So the
  honest range for that slice is 81 % to 91 % top-1.
* The notes were written by the same model family that does the coding.  Real
  notes are messier, and the clinic shorthand of the hidden slice A is only
  represented by the 60 dev notes' conventions sheet.
* 33 % of the dev-like group is an "unspecified" code (dev: 23 %), and these
  are answered well.

**Where the remaining misses are.** The right code is in the candidate list
for 96 % of notes in every group, so retrieval is not what loses points once
the model path runs.  Of 25 wrong top answers, 5 are the wrong level or a
neighbour in the right family (functional constipation before functional
defaecation disorder; the category where the note names the excoriation).  20
name another family: on 3 the answer is still the background hypertension
alone, because neither retrieval nor the model recognised the real diagnosis;
on 5 the note states two real diagnoses and the label wants the other one
first; two are traditional-medicine chapter codes ("Cough disorder (TM2)");
the rest are neighbour families and labels I would myself call debatable.

**Not done, and why.** Generated synonyms for all 18,375 codes (about $0.30).
It would raise the no-key path, which answers 52 % top-1 on the English
held-out notes.  But the graded box has a key, the extraction stage already
puts the right family in front of the model 96 % of the time, and I preferred
to spend the remaining budget on the rehearsal of the graded command.

**Revisit.** Spend the $0.30 on synonyms if the no-key path ever matters on
its own; and get real notes from other languages, which this set only
imitates.

## 22. The tests found four more faults in the patient reader — 19 Dec 2026, 23:16

**Public snapshot** `7c4b621`

**Decision.** 76 tests on the standard library's `unittest`: the model client
against a fake endpoint (budget refused before the call, HTTP 402, bad key,
missing model, rate limit, timeout, unreachable host, garbage, wrong shape,
empty reply), the run as a whole (every id answered without a key, with a
dead model path, and when the circuit breaker trips), and the hierarchy, the
category-level rule, the note reader and the lexical coder.

**What they found.** Entry 6 said the patient reader was verified on the 60
dev notes.  It was, and it was still wrong on: a blood pressure that ends its
sentence ("BP 156/98." was never read), a hyphenated age ("six-year-old"),
"30 year old woman", "gentleman of 60", and obstetric titles that do not
contain the word pregnancy ("Pre-eclampsia", "abortion") were not treated as
impossible for a man or a non-pregnant woman.  All fixed; the readings of the
60 dev notes are byte-for-byte unchanged, which is exactly why dev never
showed them.

**Also caught while writing them.** My own first test expectations were wrong
in seven places (for example I expected `CA03` for "acute tonsillitis" and
the coder correctly returns `CA03.Z`).  Tests check the writer as much as the
code.

**Revisit.** The cues and regexes are still English-first; a note in Hindi or
Swahili gets no age, sex or pregnancy reading at all unless it uses the
digit shorthand.

## 23. Proxy and request handling, 21 Dec 2026, 14:57 IST (GitHub commit time)

The public update in `f4f8e49` handles the case where an empty lowercase
proxy variable masks the configured uppercase value. The client rejects
redirects to keep credentials and notes on the intended endpoint.
Tests exercise proxy configuration and redirects with local responses.

## 24. Candidate ranking, 21 Dec 2026, 14:57 IST (GitHub commit time)

In `49bf167`, the coder checks the original note for background conditions
even after adding extracted phrases. Otherwise a stable condition can look
like the reason for the visit. The model path can use semantic retrieval.
The offline ranker also uses WHO definitions. Local prediction errors are
counted and isolated so one note cannot prevent output for the rest.

## 25. Aliases and diagnosis details, 21 Dec 2026, 14:58 IST (GitHub commit time)

The alias additions in `49bf167` cover clinic terms such as shingles and
sprained ankle. In `b72de6d`, the offline pass also checks complete titles
and qualifiers such as “with” and “without”. The glossary uses explicit
diagnoses and selected confirmation phrases. Ambiguous translations and
free-form narratives remain important sources of errors. A useful next
check would be independent review by multilingual clinical coders.

## 26. Multilingual fallback and limited model availability, 21 Dec 2026, 17:34 IST

**Commit** `6e37cee`, based on `8108af5`.

I kept the manual-review placeholder when the text does not support a
diagnosis. The previous Docker rehearsal returned it 18 times in 300 rows.
All 18 came from non-English notes. That rehearsal used 300 distinct IDs
but only 278 distinct texts. The last 22 repeated earlier examples. Substituting arbitrary diagnoses would
hide the misses. Instead I expanded complete diagnosis phrases, normalised
digits and Arabic marks during matching, and guarded family and uncertain
statements. The tests include near-identical positive and negative cases.

The offline score on 218 synthetic notes rose from 59.5 to 60.0. Non-English
first matches rose from 4 to 7 of 56 and standalone placeholders fell from
18 to 16. The supplied dev score stayed at 72.5/75. On a separate 120-note
synthetic set the score stayed at 55.3/100. I inspected examples during
development. On 42 additional synthetic notes written separately without
using the glossary, first matches rose from 9 to 11. Of 37 non-English
examples there, only 9 matched first. This remains a major limitation.

After saving all local predictions, the model queue now prioritises nonempty
notes with no specific match. Output stays in input order. In a simulation
using saved responses from an earlier model run, allowing only 75 of 300
upgrades gave 206 first matches versus 195 in input order on the same
local predictions. Both reached 259 when all 300 upgrades were allowed.
This replay fixes the number of completed notes. It cannot measure actual
costs, latency or current model quality.

I would next have fluent clinical coders assess ambiguous and conflicting
findings, and measure the queue under realistic proxy and budget limits.

### Reproducing the comparisons in entry 26

The two additional sets are synthetic. Claude generated the 120 notes
in `eval/claude_notes.jsonl` from ICD-11 metadata. The 42 separately
written examples are in `eval/blind_notes.jsonl`. Their labels have no
clinical validation. To repeat the README evaluation on either set, replace
the input path and pass that same path to the scorer with `--notes`. All
42 examples belong to slice B, so their maximum is 25 points.

`eval/queue_replay.csv` records the original order, synthetic gold codes,
local first choice at `6e37cee`, placeholder flag and earlier model-assisted
first choice. `tests/test_replay.py` checks the arithmetic from those
frozen outputs. It cannot regenerate the earlier provider responses.

## 27. Evidence and failure handling, 21 Dec 2026, 18:25 IST

**Commit** `fix: harden fallback`, based on `6e37cee`.

A review found that the word “de” alone produced three suggestions.
I required context for ambiguous short words so that names such as
“de Quervain” still match. I also narrowed how the coder handles family
history, dismissed diagnoses and unknown subtypes. A phrase such as
“sin complicaciones” can describe a present condition.

I used the review examples for debugging. First choices matched 18/20
and 10/10 of their proposed labels after the changes. These are regression
checks. The broader results stayed at 72.5/75 on dev, 60.0/100 on 218
synthetic notes, 55.3/100 on 120 and 11/42 first matches on the smaller
set. On the 218 notes, standalone placeholders rose from 16 to 17 and
non-English first matches stayed at 7/56. I dropped the earlier 85/100
estimate because it assumed gains from earlier model runs.

The runner now saves each local answer immediately. It stops new calls to
a provider after an explicit spending refusal and still retries temporary
rate limits. For an empty reply, only explicit truncation permits one
larger output allowance. In a local mock the largest requested allowance
fell from 128,000 tokens to 6,000 when extraction always returned empty.
Concurrent requests already in flight can still finish. With more time I
would test these limits against the grading proxy and have multilingual
coders review fresh examples before extending the glossary again.

## 28. Numeric evidence, 21 Dec 2026, 19:00 IST

**Commit** `fix: require week context for gestational codes`, based on `694c65e`.

A bare age could match a gestational week and a dose could match a newborn weight, so the local coder now checks the number for nearby week or gestation wording and requires weight context for birth-weight ranges.
All four offline scores stayed unchanged, and the four unsupported KA21 subcodes disappeared.
The follow-up `fix: recognise week counts in other languages` restores multilingual week counts with newborn context, including native digits, while leaving all four offline scores unchanged.
