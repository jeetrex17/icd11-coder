"""Alias files: one JSON object per line, ``{"code": "...", "alias": "..."}``.

Aliases widen what lexical retrieval can reach ("frozen shoulder" ->
FB53.0 "Adhesive capsulitis of shoulder").  Every file also records where
the alias came from, so ``data/`` can be audited.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from collections.abc import Iterable


def load_aliases(paths: Iterable[str | Path]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{p}:{n}: not JSON ({e})") from None
                alias = str(r["alias"]).strip()
                if alias and alias not in out[r["code"]]:
                    out[r["code"]].append(alias)
    return dict(out)
