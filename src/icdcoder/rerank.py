"""Use unordered names and WHO definitions to refine the local answer only."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from math import fsum, log
from pathlib import Path
from typing import TYPE_CHECKING

from .index import CodeIndex
from .patient import fit
from .text import terms

if TYPE_CHECKING:
    from .local import Analysis, Unit

GENERIC = frozenset("disease disorder condition infection patient characterised clinical present normal".split())
WHO_TEXT = Path(__file__).resolve().parents[2] / "data/who_text.jsonl"


@lru_cache(maxsize=1)
def definitions() -> tuple[dict[str, list[str]], dict[str, float]]:
    with WHO_TEXT.open(encoding="utf-8") as f:
        docs = {r["code"]: terms(r["definition"]) for r in map(json.loads, f) if r.get("definition")}
    counts = Counter(t for tokens in docs.values() for t in set(tokens))
    return docs, {t: log(len(docs) / (1 + n)) for t, n in counts.items()}


def definition_score(code: str, query: dict[str, float]) -> float:
    docs, idf = definitions()
    tokens = docs.get(code, ())
    overlap = {t for t in tokens if t in query and t not in GENERIC and not t.isdigit()}
    # Individual symptoms match many unrelated definitions. Require several
    # distinct terms and discount longer definitions with more chances to hit.
    if len(overlap) < 4:
        return 0.0
    return fsum(query[t] * idf[t] for t in overlap) / (1 + len(tokens) / 45)


def preserve_choices(original: list[str], ranked: list[str]) -> list[str]:
    """Moving an existing alternative to first place shouldn't erase the
    other choices just to make room for variants of that alternative."""
    if ranked and ranked[0] in original[1:]:
        return list(dict.fromkeys([ranked[0], *original, *ranked]))[:3]
    return ranked


def rerank(analysis: Analysis, index: CodeIndex) -> list[str]:
    if not analysis.units:
        return []
    query, mms = analysis.note.query, index.mms

    def names(code: str) -> list[set[str]]:
        return [index.title_terms[index.pos[code]], *index.alias_terms.get(code, ())]

    def name_score(tokens: set[str]) -> float:
        matches = tokens & query.keys()
        if len(matches) < 2:
            return 0.0
        return fsum(query[t] * index.idf.get(t, 0.0) for t in matches) * len(matches) / len(tokens)

    # Preserve a leading exact diagnosis in a strongly weighted clause.
    first = mms.path(analysis.units[0].best)
    if any(ts and all(query.get(t, 0) >= 2.5 for t in ts) for c in first for ts in names(c)):
        return analysis.predict()
    # Two isolated words are too little context to overturn the lexical result.
    if sum(t.isalpha() for t in query) < 3:
        return analysis.predict()

    def score(unit: Unit) -> float:
        if unit.background:
            return unit.score
        codes = mms.path(unit.best)
        if fit(" ".join(mms.nodes[c].title for c in codes), analysis.patient) < 1:
            return unit.score
        title = max(name_score(ts) for code in codes for ts in names(code))
        definition = max(definition_score(code, query) for code in codes)
        return unit.score + 0.5 * title + definition

    units = sorted(analysis.units[:30], key=score, reverse=True)
    best = units[0].best
    twin = mms.residual_twin(best) if mms.is_unspecified(best) else []
    ranked = replace(analysis, units=units, residual=twin).predict()
    return preserve_choices(analysis.predict(), ranked)
