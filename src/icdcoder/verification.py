"""Reorder existing candidates when an explicit current diagnosis disagrees.

Only whole names in a single affirmative clause can promote an alternative.
Candidates keep their original order in the absence of decisive evidence.
"""

from __future__ import annotations

import re
from enum import IntEnum

from .index import ANTONYMS
from .text import generic_weight, read_note, terms


class Evidence(IntEnum):
    EXCLUDED = -1
    NONE = 0
    PRESENT = 1
    ASSESSED = 2


def _names(local, code):
    idx, mms = local.index, local.mms
    for node in mms.path(code):
        # A generic "asthma" mention cannot establish a subtype.
        if node != code and mms.default_leaf(node) != code:
            continue
        for words in (idx.title_terms[idx.pos[node]], *idx.alias_terms.get(node, ())):
            if any(t.isalpha() and generic_weight(t) for t in words):
                yield words


def _support(code, local, raw, active):
    names = tuple(_names(local, code))
    title = local.index.title_terms[local.index.pos[code]]
    affirmed = frozenset(t for clause in active for t, w in clause.items() if w >= 1)
    if any(ANTONYMS.get(t, frozenset()) & affirmed for t in title - affirmed):
        return Evidence.EXCLUDED
    evidence = max(
        (
            min(weights[t] for t in name)
            for weights in active
            for name in names
            if name <= weights.keys()
        ),
        default=0.0,
    )
    if evidence >= 2:
        return Evidence.ASSESSED
    if evidence >= 1:
        return Evidence.PRESENT
    if any(name <= raw for name in names):
        return Evidence.EXCLUDED
    return Evidence.NONE


def _contradicts(first, alternative, local):
    idx = local.index
    before = idx.title_terms[idx.pos[first]]
    after = idx.title_terms[idx.pos[alternative]]
    return any(ANTONYMS.get(t, frozenset()) & (after - before) for t in before - after)


def _supported(text: str, codes: list[str], local) -> list[str]:
    """Preserve membership and promote a single better-supported candidate."""
    if len(codes) < 2:
        return list(codes)
    note = read_note(text)
    active = tuple(
        {t: w / generic_weight(t) for t, w in span}
        for span, background in zip(note.spans, note.bg)
        if not background
    )
    raw = frozenset(terms(text))
    support = [_support(code, local, raw, active) for code in codes]
    idx = local.index
    titles = [idx.title_terms[idx.pos[c]] for c in codes]
    current = frozenset(t for w in active for t, v in w.items() if v >= 1)
    head = titles[0]
    explicit = [
        len(title)
        if len(title) >= 2
        and any(all(clause.get(t, 0) >= 2 for t in title) for clause in active)
        else 0
        for title in titles
    ]
    best = max(explicit)
    if best > len(head & current) and explicit.count(best) == 1:
        i = explicit.index(best)
        # A broad residual category can displace a documented symptom, but
        # shouldn't replace an unmatched specific diagnosis on title overlap.
        if i and (
            not local.mms.nodes[codes[i]].residual
            or (local.mms.nodes[codes[0]].chapter == "21" and head & current)
        ):
            return [codes[i], *codes[:i], *codes[i + 1 :]]
    best = max(support)
    if best < Evidence.PRESENT or support.count(best) != 1 or best == support[0]:
        return list(codes)
    winner = codes[support.index(best)]
    denied = any(name <= raw and not name & current for name in _names(local, codes[0]))
    # Ignore alias-only evidence for an unrelated alternate diagnosis
    # if none of its title terms is in the current record.
    if not titles[support.index(best)] & current:
        return list(codes)
    if support[0] == Evidence.EXCLUDED and (
        denied or _contradicts(codes[0], winner, local)
    ):
        return [winner, *(code for code in codes if code != winner)]
    return list(codes)


HEADER = re.compile(
    r"\b(?:final diagnosis|dx|diagnosis|assessment|impression|imp|a)\s*:\s*"
    r"([^\n.!;]{1,240})(?=[\n.!;]|$)",
    re.I,
)
UNCERTAIN = re.compile(
    r"\?|\b(?:history|stable|possible|suspected|query|rule out|ruled out|exclude|no|denies|negative|family|versus|vs|without evidence|previous|mother|father|sister|brother|daughter|son|relative|absent|not|excluded|unlikely|denied|denies|negative for)\b",
    re.I,
)


def focus(text):
    found = HEADER.findall(text)
    if not found or UNCERTAIN.search(found[-1]):
        return ""
    return re.split(r"\b(?:PMH|Plan|Rx|FHx?)\s*:", found[-1], flags=re.I)[0].strip()


def verify(text: str, codes: list[str], local) -> list[str]:
    """Reorder only the already proposed alternatives. Never modify model inputs."""
    if len(codes) < 2:
        return list(codes)
    # A doubtful assessment must not promote an alternate through either path.
    if any(UNCERTAIN.search(span) for span in HEADER.findall(text)):
        return list(codes)
    supported = _supported(text, codes, local)
    if supported != codes:
        return supported
    phrase = focus(text)
    if not phrase:
        return supported
    # A second lexical pass restricted to the assessment can separate
    # the reason for the visit from a prominent incidental condition.
    isolated = local.analyse("Dx: " + phrase)
    best = local.predict_analysis(isolated)[0]
    mms = local.mms
    if best not in codes[1:] or mms.root(best) == mms.root(codes[0]):
        return supported
    if mms.nodes[best].residual and not mms.is_unspecified(best):
        return supported
    for c in mms.path(best):
        words = local.index.title_terms[local.index.pos[c]]
        for name in (words, *local.index.alias_terms.get(c, ())):
            if len(name) >= 2 and any(
                name <= {t for t, _ in span} for span in isolated.note.spans
            ):
                return [best, *(code for code in codes if code != best)]
    return supported
