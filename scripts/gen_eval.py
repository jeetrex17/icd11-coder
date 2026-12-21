#!/usr/bin/env python3
"""Generate held-out evaluation notes, each written *from* a target ICD-11 code.

    python3 scripts/gen_eval.py --out eval/heldout_notes.jsonl --n 70/70/60

Nothing here was tuned on: the dev set's own notes are never shown, and its
gold codes are never targets.  Three groups:

* slice A, dev-like: the three dev styles at East African outpatient
  clinics, targets from primary-care chapters, half of them in families a
  dev note also touched (different code) and half elsewhere in those chapters;
* slice B, breadth: every chapter of ICD-11, in settings the dev set lacks
  (triage note, referral letter, telehealth chat, discharge summary ...);
* slice B, languages: fourteen languages, primary-care targets;
* slice B, category level: notes that name a category and stop there, for
  the 207 categories that have children but no "unspecified" child (the
  right answer is then the category itself; DECISIONS.md entry 17).

The gold is the code the note was written from.  That is only as good as
the writer, so scripts/check_eval.py re-codes every note independently and
lists the disagreements for a human to rule on.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.aliases import load_aliases  # noqa: E402
from icdcoder.index import CodeIndex  # noqa: E402
from icdcoder.llm import Budget, Client, LLMError, PRICES  # noqa: E402
from icdcoder.mms import MMS  # noqa: E402
from icdcoder.prompts import fill, json_object  # noqa: E402

PRIMARY = ("01", "05", "06", "08", "09", "10", "11", "12", "13", "14", "15", "16")
SYMPTOM = ("MA", "MB", "MC", "MD", "ME", "MF", "MG", "MH")  # chapter 12 prefixes

STYLES = {
    "typed_consult": "a SOAP-style typed clinic note with abbreviations (S:, O:, Ix:, A:, P:), vitals, some test results, and a plan with drug names and doses",
    "short_consult": "a very short telegraphic note of 25 to 60 words, heavy abbreviations, the diagnosis in shorthand",
    "ambient_transcript": "a transcript of the doctor-patient conversation with 'Doctor:' and 'Patient:' turns, where the doctor explains the diagnosis in plain words",
    "er_triage": "an emergency-unit triage note: presenting complaint, vitals, a few lines of history, and the triage impression",
    "referral_letter": "a referral letter from a clinician to a specialist, with history, examination findings, assessment and the request",
    "telehealth_chat": "a telehealth text chat between a patient and a clinician, short turns, the clinician's conclusion at the end",
    "nursing_note": "a nurse's note from an outpatient or day ward, in full sentences",
    "discharge_summary": "a brief discharge summary after a short admission: presenting problem, findings, diagnosis, treatment, follow-up",
    "narrative": "an old-style free-text narrative note in full sentences with no headers or abbreviations",
    "specialist_letter": "a specialist outpatient consultation letter to the referring clinician",
}
DEV_STYLES = ("typed_consult", "short_consult", "ambient_transcript")
EAST_AFRICA = ("Kenya", "Kenya", "Kenya", "Kenya", "Tanzania", "Uganda")
REGIONS = [
    "Kenya", "Tanzania", "Uganda", "India", "Nigeria", "Ghana", "Philippines", "Pakistan", "Bangladesh",
    "South Africa", "United Kingdom", "United States", "Australia", "Egypt", "Brazil",
]
# language, where it is spoken, how many notes
LANGUAGES = [
    ("Swahili", "Kenya or Tanzania", 12), ("Hindi in Devanagari script", "India", 8), ("Spanish", "Mexico or Spain", 6),
    ("French", "Senegal or France", 6), ("Portuguese", "Brazil or Mozambique", 4), ("Arabic", "Egypt", 4),
    ("Gujarati in Gujarati script", "India", 4), ("Mandarin Chinese in Chinese characters", "China", 3),
    ("Russian", "Russia", 3), ("Bengali in Bengali script", "Bangladesh", 2), ("Amharic", "Ethiopia", 2),
    ("Yoruba", "Nigeria", 2), ("Luganda", "Uganda", 2), ("Turkish", "Turkey", 2),
]

SYSTEM = "You write realistic clinical notes for a coding benchmark. Reply with a JSON object only."
USER = """Write ONE clinical note for a visit whose assessment is exactly this ICD-11 category.

CODE: {code}
TITLE: {title}
WHERE IT SITS: {path}
WHAT IT MEANS: {definition}
MUST NOT FIT THIS NOTE ({others_label}): {siblings}

Requirements
- The note must support {code} and nothing more or less specific. {detail_line}
- Mention the patient's age and sex in the usual shorthand of the setting.
- Add realistic background: some relevant negatives, one stable comorbidity with its medication, a plan with drugs. Background conditions must be clearly secondary.
- Write the diagnosis the way a clinician there would say it (local words, abbreviations, synonyms), not by copying the title. Never write an ICD code.
- {style_line}
- Length: about {words} words. LANGUAGE: {language}. Setting: {region}.

Return JSON only: {{"text": "the note", "stated": ["the details you wrote that pin the code down"], "avoided": ["the sibling details you deliberately left out"]}}"""


def words(text: str) -> int:
    """Word count that also works for scripts that do not put spaces between words."""
    return len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text)) + len(
        [w for w in text.split() if not re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", w)]
    )


def pick_targets(mms: MMS, dev_gold: set[str], rng: random.Random, n_a: int, n_b: int, n_l: int, n_s: int = 0) -> list[tuple]:
    leaves = [c for c in sorted(mms.nodes) if mms.is_leaf(c) and c not in dev_gold]
    own_default = [c for c in sorted(mms.nodes) if not mms.is_leaf(c) and mms.default_leaf(c) == c]
    primary = [c for c in leaves if mms.nodes[c].chapter in PRIMARY or c[:2] in SYMPTOM]
    dev_roots = {mms.root(c) for c in dev_gold}

    def weight(c: str) -> float:
        # half in families the dev set touched; common conditions sit high in the tree
        return (3.0 if mms.root(c) in dev_roots else 1.0) * (1.0 if len(mms.path(c)) <= 2 else 0.4)

    def draw(pool: list[str], weighted: bool, k: int, taken: set[str]) -> list[str]:
        out: list[str] = []
        while len(out) < k:
            c = rng.choices(pool, weights=[weight(x) for x in pool] if weighted else None, k=1)[0]
            if c not in taken:
                taken.add(c)
                out.append(c)
        return out

    taken: set[str] = set()
    a = draw(primary, True, n_a, taken)
    b = draw(leaves, False, n_b, taken)  # every chapter, uniformly
    langs = [(name, region) for name, region, k in LANGUAGES for _ in range(k)]
    rng.shuffle(langs)
    out = [("A", c) for c in a] + [("breadth", c) for c in b]
    out += [("lang", c, *langs[i]) for i, c in enumerate(draw(primary, True, n_l, taken))]
    out += [("stem", c) for c in draw(own_default, False, n_s, taken)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval/heldout_notes.jsonl"))
    ap.add_argument("--n", default="70/70/60", help="slice A / breadth / languages / category-level (fixed seed: the ids of the first groups do not move when the last grows)")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--budget", type=float, default=0.20)
    ap.add_argument("--ledger", default=os.environ.get("ICDCODER_LEDGER", str(ROOT / "runs/spend.jsonl")))
    ap.add_argument("--replace", action="store_true", help="overwrite the output file instead of adding what is missing")
    ap.add_argument("--effort", default="low", help="reasoning effort; 'none' turns off a Claude model's up-front thinking")
    ap.add_argument("--prefix", default="held", help="note id prefix, so a set from another writer keeps its own ids")
    ap.add_argument("--only", default="", help="comma-separated ids to write again (the rest are kept)")
    a = ap.parse_args()
    parts = [int(x) for x in a.n.split("/")]
    n_a, n_b, n_l = parts[:3]
    n_s = parts[3] if len(parts) > 3 else 0

    mms = MMS.load(ROOT / "public/data/mms-2026-01.json")
    index = CodeIndex(mms, load_aliases(sorted((ROOT / "data/aliases").glob("*.jsonl"))))
    who_path = ROOT / "data/who_text.jsonl"
    who = {r["code"]: r for r in map(json.loads, open(who_path, encoding="utf-8"))} if who_path.exists() else {}
    dev_gold = {g for n in map(json.loads, open(ROOT / "public/data/dev_notes.jsonl", encoding="utf-8")) for g in n["gold"]}
    rng = random.Random(a.seed)
    targets = pick_targets(mms, dev_gold, rng, n_a, n_b, n_l, n_s)

    # (code, slice, group, style, language, region)
    plan: list[tuple[str, str, str, str, str, str]] = []
    other_styles = [s for s in STYLES if s not in DEV_STYLES]
    for t in targets:
        group, code = t[0], t[1]
        if group == "A":
            plan.append((code, "A", group, rng.choice(DEV_STYLES), "English", rng.choice(EAST_AFRICA)))
        elif group == "lang":
            plan.append((code, "B", group, rng.choice(list(STYLES)), t[2], t[3]))
        else:  # every chapter, in settings the dev set lacks
            plan.append((code, "B", group, rng.choice(other_styles), "English", rng.choice(REGIONS)))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    have: set[str] = set()
    again = {x.strip() for x in a.only.split(",") if x.strip()}
    if out.exists() and not a.replace:
        rows = [json.loads(l) for l in open(out, encoding="utf-8")]
        have = {r["id"] for r in rows} - again
        rows = [r for r in rows if r["id"] not in again]
    lock = threading.Lock()
    client = Client(Budget(a.budget), timeout=120)

    def write(i: int) -> None:
        code, sl, group, style, language, region = plan[i]
        nid = f"{a.prefix}-{i:03d}"
        if nid in have or (again and nid not in again):
            return
        node = mms.nodes[code]
        parent = mms.parent.get(code)
        stem = not mms.is_leaf(code)
        if stem:  # the note must stop at the category: its children must not fit
            sibs = [f"{mms.nodes[k].code} {mms.nodes[k].title}" for k in mms.children.get(code, ())]
            others_label = "CHILDREN of the category"
        else:
            sibs = [f"{mms.nodes[s].code} {mms.nodes[s].title}" for s in mms.children.get(parent, ()) if s != code] if parent else []
            others_label = "SIBLINGS"
        disc = [t for t in sorted(index.disc_terms[index.pos[code]]) if len(t) > 2 and not t.isdigit()] if parent else []
        if stem:
            named = ", ".join(disc[:6]) or "use its title words"
            detail = f"The note MUST name this category plainly ({named}) and MUST NOT state any detail that would make one of its CHILDREN fit: no type, site, side, class, cause, organism or other qualifier taken from a child title. The clinician may say the type is not yet known or not recorded."
        elif node.residual:
            detail = "This is an 'unspecified' category: the note must NOT state any detail that would pick a sibling (" + ", ".join(disc[:6]) + ")."
        elif disc:
            detail = "The note MUST clearly state each of these distinguishing details: " + ", ".join(disc[:6]) + "."
        else:
            detail = "The note must clearly describe this condition."
        prompt = fill(
            USER,
            code=code,
            title=node.title,
            path=" > ".join(mms.nodes[c].title for c in mms.path(code)),
            definition=(who.get(code, {}).get("definition") or "no definition available")[:700],
            others_label=others_label,
            siblings="; ".join(sibs[:12]) or "none",
            detail_line=detail,
            style_line=f"Style: {style}, i.e. {STYLES[style]}.",
            words=str(rng.choice([40, 60, 90, 120, 160])),
            language=language,
            region=region,
        )
        try:
            r = client.complete(PRICES[a.model], [{"role": "user", "content": prompt}], 3000, system=SYSTEM, effort=a.effort)
            obj = json_object(r.text)
            text = str(obj.get("text", "")).strip()
            if words(text) < 8:
                raise ValueError(f"note too short: {text[:200]!r}")
        except (LLMError, ValueError) as e:
            with lock:
                print(f"{nid} {code} failed: {e}", file=sys.stderr)
            return
        with lock:
            rows.append(
                {
                    "id": nid,
                    "text": text,
                    "gold": [code],
                    "slice": sl,
                    "group": group,
                    "style": style,
                    "language": language,
                    "region": region,
                    "target": node.title,
                    "stated": obj.get("stated"),
                    "avoided": obj.get("avoided"),
                    "generator": a.model,
                }
            )

    t0 = time.monotonic()
    todo = [i for i in range(len(plan)) if f"{a.prefix}-{i:03d}" not in have and (not again or f"{a.prefix}-{i:03d}" in again)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, todo))
    rows.sort(key=lambda r: r["id"])
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    spent = client.budget.spent
    if spent and a.ledger:
        with open(a.ledger, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": "gen-eval", "model": a.model, "notes": len(rows), "calls": client.budget.calls, "usd": round(spent, 6)}
                )
                + "\n"
            )
    print(f"wrote {len(rows)} notes to {out} in {time.monotonic() - t0:.0f}s; ${spent:.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
