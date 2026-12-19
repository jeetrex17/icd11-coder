#!/usr/bin/env python3
"""Score a predictions file on the held-out notes, group by group.

    python3 scripts/heldout_score.py runs/held_luna.jsonl
    python3 scripts/heldout_score.py runs/held_luna.jsonl --show lang     # the misses of one group

score.py arithmetic (75 points for slice A, 25 for slice B) on
eval/heldout_notes.jsonl, plus the three groups the set was written in,
because they fail in different ways: dev-like notes, every chapter in other
settings, and other languages.  The headline is the score.py number; the
groups say where it comes from.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.mms import MMS, normalize  # noqa: E402


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--notes", default=str(ROOT / "eval/heldout_notes.jsonl"))
    ap.add_argument("--show", action="append", help="print the misses of this group (A, breadth, lang, stem)")
    ap.add_argument("--show-top1", action="store_true", help="with --show, print every note whose top-1 is wrong")
    a = ap.parse_args()

    notes = load(a.notes)
    mms = MMS.load(ROOT / "public/data/mms-2026-01.json")
    preds = {}
    for p in load(a.pred):
        preds.setdefault(p["id"], (p.get("codes") or [])[:3])

    slice_st = defaultdict(Counter)
    group_st = defaultdict(Counter)
    lang_st = defaultdict(Counter)
    wrong = defaultdict(list)
    for n in notes:
        g = n.get("group", "A" if n.get("slice") == "A" else "breadth")
        gold = {normalize(x) for x in n["gold"]}
        codes = [normalize(c) for c in preds.get(n["id"], [])]
        codes = [c for c in codes if c and c in mms]
        top1 = bool(codes) and codes[0] in gold
        top3 = any(c in gold for c in codes)
        for st in (slice_st[n.get("slice", "A")], group_st[g], lang_st[n.get("language", "English") if g == "lang" else "all"]):
            st["n"] += 1
            st["top1"] += top1
            st["top3"] += top3
        if not top3 or (not top1 and a.show_top1):
            wrong[g].append((n, codes))

    total = 0.0
    present = 0.0
    for s, w in (("A", 75.0), ("B", 25.0)):
        st = slice_st[s]
        if not st["n"]:
            continue
        pts = w * (2 / 3 * st["top1"] / st["n"] + 1 / 3 * st["top3"] / st["n"])
        total += pts
        present += w
        print(f"slice {s}: n={st['n']}  top1 {st['top1'] / st['n']:.3f}  top3 {st['top3'] / st['n']:.3f}  points {pts:.1f} / {w:.0f}")
    print(f"SCORE {total:.1f} / {present:.0f}")
    for g, st in group_st.items():
        print(f"  group {g:8s} n={st['n']:3d}  top1 {st['top1'] / st['n']:.3f}  top3 {st['top3'] / st['n']:.3f}")
    for lang, st in sorted(lang_st.items(), key=lambda kv: kv[1]["top1"] / kv[1]["n"]):
        if lang != "all":
            print(f"    {lang[:38]:38s} n={st['n']:3d}  top1 {st['top1'] / st['n']:.2f}  top3 {st['top3'] / st['n']:.2f}")
    for g in a.show or ():
        for n, codes in wrong[g]:
            gtitle = ", ".join(f"{x} {mms.nodes[x].title}" if x in mms else x for x in n["gold"])
            print(f"\n{g} {n['id']} [{n.get('style')} | {n.get('language')}]\n   gold: {gtitle}\n   pred: " + ", ".join(f"{c} {mms.nodes[c].title[:50]}" if c in mms else str(c) for c in codes))
            print("   note: " + n["text"][:600].replace("\n", " / "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
