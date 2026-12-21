"""Semantic retrieval: the extraction stage's phrases against every code's
title and WHO terms, by embedding.

Lexical retrieval misses a diagnosis worded differently from its title
("postprocedural adrenal insufficiency" for "Postprocedural adrenocortical
hypofunction").  The vectors for titles and terms are computed ahead of time
by ``scripts/build_embeddings.py`` and ship in ``data/embed/``; at run time
only the note's few phrases are embedded, on api.openai.com, which the
graded network allows.  Standard library only: ``math.sumprod`` does a dot
product in C, so a scan of every row takes a few tens of milliseconds.
"""
from __future__ import annotations

import json
import math
from array import array
from pathlib import Path


class EmbedIndex:
    def __init__(self, directory: str | Path) -> None:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.model, self.dims = meta["model"], meta["dims"]
        self.codes: list[str] = json.loads((d / "codes.json").read_text(encoding="utf-8"))
        flat = array("b")
        flat.frombytes((d / "vectors.i8").read_bytes())
        if len(flat) != len(self.codes) * self.dims:
            raise ValueError(f"{d}: {len(flat)} values for {len(self.codes)} rows of {self.dims}")
        n = self.dims
        self.rows = [flat[i * n : (i + 1) * n] for i in range(len(self.codes))]
        self.norms = [math.sqrt(math.sumprod(r, r)) or 1.0 for r in self.rows]

    @staticmethod
    def available(directory: str | Path) -> bool:
        d = Path(directory)
        return all((d / f).exists() for f in ("meta.json", "codes.json", "vectors.i8"))

    def search(self, vector: list[float], k: int = 10) -> list[tuple[str, float]]:
        """The ``k`` best distinct codes for one query vector, best first."""
        qn = math.sqrt(math.sumprod(vector, vector)) or 1.0
        sims = [math.sumprod(r, vector) / (nr * qn) for r, nr in zip(self.rows, self.norms)]
        order = sorted(range(len(sims)), key=sims.__getitem__, reverse=True)
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for i in order:
            c = self.codes[i]
            if c not in seen:
                seen.add(c)
                out.append((c, sims[i]))
                if len(out) >= k:
                    break
        return out


def quantize(vector: list[float]) -> array:
    """Unit vector to int8; the scale only has to keep components inside +-127."""
    n = math.sqrt(sum(x * x for x in vector)) or 1.0
    return array("b", (max(-127, min(127, round(x / n * 400))) for x in vector))
