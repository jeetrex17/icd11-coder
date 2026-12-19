#!/usr/bin/env python3
"""Run the coder on a labelled notes file and show what it got wrong.

    python3 scripts/dev_eval.py                       # local path on the dev set
    python3 scripts/dev_eval.py -v                    # one line per note
    python3 scripts/dev_eval.py --pred runs/p.jsonl   # score an existing prediction file

The score line reproduces score.py's arithmetic; the point of this script is
the error analysis underneath it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.aliases import load_aliases  # noqa: E402
from icdcoder.index import CodeIndex  # noqa: E402
from icdcoder.local import LocalCoder  # noqa: E402
from icdcoder.mms import MMS, normalize  # noqa: E402


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", default=str(ROOT / "public/data/dev_notes.jsonl"))
    ap.add_argument("--mms", default=str(ROOT / "public/data/mms-2026-01.json"))
    ap.add_argument("--aliases", action="append")
    ap.add_argument("--pred", help="score this prediction file instead of running the local coder")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every note, not just misses")
    ap.add_argument("--show", type=int, default=5, help="top-N units to show per note")
    a = ap.parse_args()

    notes = load_jsonl(a.notes)
    mms = MMS.load(a.mms)
    preds = {}
    units_by_id = {}
    if a.pred:
        for p in load_jsonl(a.pred):
            preds[p["id"]] = p["codes"][:3]
    else:
        alias_files = [Path(p) for p in (a.aliases or sorted((ROOT / "data/aliases").glob("*.jsonl")))]
        index = CodeIndex(mms, load_aliases(alias_files))
        coder = LocalCoder(mms, index)
        for n in notes:
            us = coder.units(n["text"])
            units_by_id[n["id"]] = us
            preds[n["id"]] = coder.predict(n["text"])

    t1 = t3 = n_all = 0
    recall = {1: 0, 3: 0, 5: 0, 10: 0, 20: 0}
    for n in notes:
        gold = {normalize(g) for g in n["gold"]}
        codes = [c for c in preds[n["id"]] if normalize(c) in mms]
        hit1 = bool(codes) and codes[0] in gold
        hit3 = any(c in gold for c in codes)
        t1 += hit1
        t3 += hit3
        n_all += 1
        if units_by_id:
            roots = [u.root for u in units_by_id[n["id"]]]
            # the gold is reachable if its own subtree, or the subtree of an
            # ancestor that is not itself in the list, is among the units
            g_root = {mms.root(g) for g in gold}
            rank = min((i for i, r in enumerate(roots) if r in g_root), default=None)
            for k in recall:
                recall[k] += rank is not None and rank < k
        if hit1 and not a.verbose:
            continue
        flag = "ok3 " if hit3 else "MISS"
        print(f"\n{flag} {n['id']} [{n.get('style', '')}]")
        print("   gold:", ", ".join(f"{g} {mms.nodes[g].title}" if g in mms else g for g in gold))
        for c in preds[n["id"]][:3]:
            mark = "*" if normalize(c) in gold else " "
            print(f"   pred:{mark} {c} {mms.nodes[normalize(c)].title if normalize(c) in mms else '(invalid)'}")
        if units_by_id:
            us = units_by_id[n["id"]]
            for u in us[: a.show]:
                print(
                    f"     unit #{us.index(u) + 1} {u.root} {mms.nodes[u.root].title[:55]:55s}"
                    f" s={u.score:6.2f} best={u.best} default={u.default}"
                )
            if not hit1:
                for g in gold:
                    if g in mms and g not in [x for x in preds[n["id"]]]:
                        leaf_hits = {c: s for u in us for c, s in u.leaves}
                        print(
                            f"     gold {g}: in units at rank "
                            f"{next((i + 1 for i, u in enumerate(us) if u.root == mms.root(g)), None)}"
                            f", leaf score {leaf_hits.get(g, 0):.2f}"
                        )
    print(f"\nnotes {n_all}  top1 {t1 / n_all:.3f}  top3 {t3 / n_all:.3f}")
    if units_by_id:
        print(
            "gold subtree in top-k units: "
            + "  ".join(f"R@{k} {v / n_all:.2f}" for k, v in recall.items())
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
