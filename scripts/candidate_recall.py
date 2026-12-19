#!/usr/bin/env python3
"""Was the gold code among the candidates the selection model was shown?

    python3 scripts/candidate_recall.py eval/heldout_notes.jsonl runs/held_luna_log.jsonl

Rebuilds the candidate outline of every note from the phrases and codes the
extraction stage produced (they are in the run's log), so a miss can be put
in one of two boxes: retrieval never offered the right code, or the model
was offered it and chose another.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.aliases import load_aliases  # noqa: E402
from icdcoder.candidates import outline  # noqa: E402
from icdcoder.index import CodeIndex  # noqa: E402
from icdcoder.local import LocalCoder  # noqa: E402
from icdcoder.mms import MMS, normalize  # noqa: E402


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> int:
    notes_path, log_path = sys.argv[1], sys.argv[2]
    mms = MMS.load(ROOT / "public/data/mms-2026-01.json")
    index = CodeIndex(mms, load_aliases(sorted((ROOT / "data/aliases").glob("*.jsonl"))))
    local = LocalCoder(mms, index)
    notes = {n["id"]: n for n in load(notes_path)}
    seen = set()
    st = defaultdict(Counter)
    for r in load(log_path):
        if r["id"] in seen or r.get("source") == "local":
            continue
        seen.add(r["id"])
        n = notes[r["id"]]
        g = n.get("group", "A")
        gold = {normalize(x) for x in n["gold"]}
        an = local.analyse(n["text"], extra=r.get("extracted") or [], add=r.get("guessed") or [])
        scores = {c: h.full for c, h in an.hits.items()}
        text, count = outline(mms, an.units, scores, max_codes=220)
        shown = {line.strip().split(" ", 1)[0] for line in text.splitlines()}
        in_gold = bool(gold & shown)
        family = any(any(a in shown for a in mms.path(x)) for x in gold)
        pred = {normalize(c) for c in r["codes"]}
        st[g]["n"] += 1
        st[g]["gold shown"] += in_gold
        st[g]["family shown"] += family
        st[g]["top1"] += bool(r["codes"]) and normalize(r["codes"][0]) in gold
        if normalize(r["codes"][0]) not in gold:
            st[g]["wrong, gold shown"] += in_gold
            st[g]["wrong, gold not shown"] += not in_gold
        if not in_gold:
            print(f"{g:8s} {n['id']} gold {n['gold']} {'(family shown)' if family else '(family absent)'} pred {r['codes'][:2]} | {r.get('extracted', [])[:3]} | {n['text'][:110]!r}")
    for g, s in st.items():
        n = s["n"]
        print(f"{g:8s} n={n} gold shown {s['gold shown'] / n:.2f} family shown {s['family shown'] / n:.2f} top1 {s['top1'] / n:.2f} | wrong top1: gold was shown {s['wrong, gold shown']}, not shown {s['wrong, gold not shown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
