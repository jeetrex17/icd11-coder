#!/usr/bin/env python3
"""Check the reference labels of generated evaluation notes, independently of the coder.

    python3 scripts/check_eval.py eval/heldout_notes.jsonl              # report
    python3 scripts/check_eval.py eval/heldout_notes.jsonl --only-flagged
    python3 scripts/check_eval.py eval/heldout_notes.jsonl --apply eval/rulings.json

Each note was written from a target code (scripts/gen_eval.py).  The writer
knows the target, so the label needs a second pair of eyes: a verifier call
sees the note, the target with its WHO definition, and the target's siblings
and answers what the main assessment is, which of those codes the note
supports best, and whether the details that single the target out are stated.
The verifier never sees what the coder answered.

Notes the verifier does not confirm are listed for a human ruling.  Rulings
live in a JSON file ({"held-003": {"action": "keep|drop|set", "gold": [...],
"note": "why"}}) and --apply rewrites the notes file with them, so every
change to a reference label is on record.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.llm import Budget, Client, LLMError, PRICES  # noqa: E402
from icdcoder.mms import MMS  # noqa: E402
from icdcoder.prompts import fill, json_object  # noqa: E402

SYSTEM = "You are a certified clinical coder checking reference labels of a coding benchmark against ICD-11. Reply with a JSON object only."
USER = """A clinical note was written so that the assessment a coder should give it is exactly this ICD-11 category:

TARGET: {code} {title}
WHERE IT SITS: {path}
WHAT IT MEANS: {definition}
{others_label}: {siblings}

THE GOLD RULE: the right code is the most specific one the note supports. A parent does not count when one of its children fits. An "unspecified" category is right only when the note lacks the detail its siblings need; an "other specified" category is right only when the note names a specific entity that has no code of its own.

THE NOTE (language: {language}):
{text}

Answer for yourself, then reply with JSON only:
{{"main": "the note's main assessment, in English, in a few words",
"main_is_target": true or false  (the target condition is the main reason for the visit, not a background problem),
"best": "the one code from TARGET, {others_label} or the parent of TARGET that the note supports best",
"target_details_stated": true or false  (the note states the details that distinguish the target from its siblings),
"other_sibling_details": ["codes of siblings whose distinguishing details the note also states"],
"reason": "the words of the note that decide it, one or two sentences",
"confidence": 0 to 100}}"""


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notes")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--budget", type=float, default=0.25)
    ap.add_argument("--out", help="cache verifier answers here (JSONL) and reuse it on the next run")
    ap.add_argument("--refresh", action="store_true", help="ask again about every note")
    ap.add_argument("--only-flagged", action="store_true", help="print only the notes the verifier did not confirm")
    ap.add_argument("--apply", metavar="RULINGS", help="apply this rulings file to the notes and exit")
    a = ap.parse_args()

    path = Path(a.notes)
    rows = load_jsonl(path)
    rulings_path = Path(a.apply) if a.apply else path.parent / "rulings.json"
    rulings = json.loads(rulings_path.read_text(encoding="utf-8")) if rulings_path.exists() else {}

    if a.apply:
        kept = []
        for r in rows:
            ru = rulings.get(r["id"])
            if not ru or ru.get("action", "keep") == "keep":
                kept.append(r)
            elif ru["action"] == "set":
                kept.append({**r, "gold": list(ru["gold"]), "ruled": ru["note"]})
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        print(f"{path}: {len(rows)} -> {len(kept)} notes after rulings from {rulings_path}")
        return 0

    mms = MMS.load(ROOT / "public/data/mms-2026-01.json")
    who_path = ROOT / "data/who_text.jsonl"
    who = {r["code"]: r for r in map(json.loads, open(who_path, encoding="utf-8"))} if who_path.exists() else {}

    cache_path = Path(a.out) if a.out else None
    cache: dict[str, dict] = {}
    if cache_path and cache_path.exists() and not a.refresh:
        for c in load_jsonl(cache_path):
            cache[c["id"]] = c
    lock = threading.Lock()
    client = Client(Budget(a.budget), timeout=120)

    def ask(r: dict) -> None:
        if r["id"] in cache or r["id"] in rulings and rulings[r["id"]].get("action") in ("keep", "set"):
            return
        code = r["gold"][0]
        node = mms.nodes[code]
        parent = mms.parent.get(code)
        if not mms.is_leaf(code):  # the label is the category itself: its children must not fit
            others_label = "CHILDREN of the target, codes that must NOT fit this note"
            sibs = [f"{s} {mms.nodes[s].title}" for s in mms.children.get(code, ())]
        else:
            others_label = "SIBLINGS of the target, codes that must NOT fit this note"
            sibs = [f"{s} {mms.nodes[s].title}" for s in mms.children.get(parent, ()) if s != code] if parent else []
        w = who.get(code, {})
        meaning = " ".join(x for x in [(w.get("definition") or "")[:600], "Inclusions: " + "; ".join(w.get("inclusions", [])[:10]) if w.get("inclusions") else ""] if x)
        prompt = fill(
            USER,
            code=code,
            title=node.title,
            path=" > ".join(mms.nodes[c].title for c in mms.path(code)),
            definition=meaning or "no definition available",
            others_label=others_label,
            siblings="; ".join(sibs[:15]) or "none",
            language=r.get("language", "English"),
            text=r["text"][:3000],
        )
        try:
            rep = client.complete(PRICES[a.model], [{"role": "user", "content": prompt}], 1400, system=SYSTEM, effort="low")
            v = json_object(rep.text)
            ans = {
                "id": r["id"],
                "target": code,
                "main": str(v.get("main", "")),
                "main_is_target": bool(v.get("main_is_target", False)),
                "best": str(v.get("best", "")),
                "target_details_stated": bool(v.get("target_details_stated", False)),
                "other_sibling_details": list(v.get("other_sibling_details") or []),
                "reason": str(v.get("reason", "")),
                "confidence": v.get("confidence", 0),
                "model": a.model,
            }
        except (LLMError, ValueError) as e:
            ans = {"id": r["id"], "target": code, "error": str(e), "model": a.model}
        with lock:
            cache[r["id"]] = ans
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ans, ensure_ascii=False) + "\n")

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(ask, rows))

    confirmed = flagged = errored = 0
    for r in rows:
        v = cache.get(r["id"], {})
        if "error" in v:
            errored += 1
            print(f"\nERROR {r['id']} {r['gold'][0]} {r['target']}: {v['error']}")
            continue
        target = str(v.get("best", "")).split()[0] if v.get("best") else ""
        # a residual or category-level target has no sibling detail to state
        nothing_to_state = mms.is_unspecified(r["gold"][0]) or mms.nodes[r["gold"][0]].residual or not mms.is_leaf(r["gold"][0])
        ok = target in r["gold"] and v["main_is_target"] and not v["other_sibling_details"] and (v["target_details_stated"] or nothing_to_state or len(r["gold"]) > 1)
        ru = rulings.get(r["id"])
        if ok:
            confirmed += 1
            if not a.only_flagged:
                print(f"ok    {r['id']} [{r.get('slice')} {r.get('language', '')[:10]}] {r['gold'][0]} {r['target'][:50]}")
            continue
        flagged += 1
        print(f"\nFLAG  {r['id']} [{r.get('slice')} | {r.get('style')} | {r.get('language')} | {r.get('region')}]")
        print(f"   target {r['gold'][0]} {r['target']}  | verifier's best: {v.get('best')}  | main: {v.get('main')}")
        print(f"   main_is_target={v.get('main_is_target')} target_details_stated={v.get('target_details_stated')} other_sibling_details={v.get('other_sibling_details')} confidence={v.get('confidence')}")
        print(f"   reason: {v.get('reason')}")
        print(f"   ruling: {ru['action'] if ru else 'none yet'}" + (f" ({ru['note']})" if ru else ""))
        print("   note: " + r["text"][:900].replace("\n", " / "))
    print(f"\n{len(rows)} notes: {confirmed} confirmed, {flagged} flagged, {errored} errored; {time.monotonic() - t0:.0f}s; ${client.budget.spent:.4f}")
    ledger = os.environ.get("ICDCODER_LEDGER")
    if client.budget.spent and ledger:
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": "check-eval", "model": a.model, "calls": client.budget.calls, "usd": round(client.budget.spent, 6)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
