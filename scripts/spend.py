#!/usr/bin/env python3
"""What has been spent so far, from the ledger every run appends to.

    python3 scripts/spend.py [--limit 2.00] [--by model]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ledger", default=str(Path(__file__).resolve().parents[1] / "runs/spend.jsonl"))
ap.add_argument("--limit", type=float, default=2.00)
ap.add_argument("--by", choices=["model", "tag"], help="break the total down")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.ledger, encoding="utf-8") if l.strip()] if Path(a.ledger).exists() else []
total = sum(r["usd"] for r in rows)
for r in rows:
    print(f"{r['at']}  {r.get('model') or '-':22s} {r['tag']:28s} {r.get('notes', '-'):>4} notes {r['calls']:5d} calls  ${r['usd']:.4f}")
if a.by:
    groups = defaultdict(float)
    for r in rows:
        groups[r.get(a.by) or "-"] += r["usd"]
    print()
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} ${v:.4f}")
print(f"\ntotal ${total:.4f} of ${a.limit:.2f}; ${a.limit - total:.4f} left")
