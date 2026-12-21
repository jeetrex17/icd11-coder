#!/usr/bin/env python3
"""Embed every code's title and its WHO / manual terms into data/embed/.

    OPENAI_API_KEY=... python3 scripts/build_embeddings.py

One row per (code, text): the title, plus every alias in data/aliases.
Rows are int8 after normalising (see icdcoder.embed.quantize).  Costs about
a cent; run once, commit the output.  Needs Python 3.12 (math.sumprod).
"""
from __future__ import annotations

import json
import sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.aliases import load_aliases  # noqa: E402
from icdcoder.embed import quantize  # noqa: E402
from icdcoder.llm import EMBED_DIMS, EMBED_MODEL, Budget, Client  # noqa: E402
from icdcoder.mms import MMS  # noqa: E402

OUT = ROOT / "data/embed"
BATCH = 1000


def main() -> int:
    mms = MMS.load(ROOT / "public/data/mms-2026-01.json")
    aliases = load_aliases(sorted((ROOT / "data/aliases").glob("*.jsonl")))
    rows: list[tuple[str, str]] = []
    for code, node in mms.nodes.items():
        seen = {node.title.lower()}
        rows.append((code, node.title))
        for a in aliases.get(code, []):
            if a.lower() not in seen:
                seen.add(a.lower())
                rows.append((code, a))
    print(f"{len(rows)} rows for {len(mms)} codes", file=sys.stderr)

    client = Client(Budget(0.20), timeout=120)
    flat = array("b")
    for i in range(0, len(rows), BATCH):
        for v in client.embed([t for _, t in rows[i : i + BATCH]]):
            flat.extend(quantize(v))
        print(f"  {min(i + BATCH, len(rows))}/{len(rows)}  ${client.budget.spent:.4f}", file=sys.stderr)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vectors.i8").write_bytes(flat.tobytes())
    (OUT / "codes.json").write_text(json.dumps([c for c, _ in rows]), encoding="utf-8")
    (OUT / "meta.json").write_text(
        json.dumps({"model": EMBED_MODEL, "dims": EMBED_DIMS, "rows": len(rows), "source": "MMS titles + data/aliases"}, indent=1),
        encoding="utf-8",
    )
    print(f"wrote {OUT} (${client.budget.spent:.4f})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
