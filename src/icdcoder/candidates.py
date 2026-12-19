"""The candidate list the model chooses from.

Retrieval ranks whole subtrees.  The list shows each subtree as an indented
outline so the model can see which codes sit under which, and stop at the
level the note supports.
"""
from __future__ import annotations

from collections.abc import Mapping

from .local import Unit
from .mms import MMS


def outline(mms: MMS, units: list[Unit], scores: Mapping[str, float], max_codes: int = 220, max_unit: int = 60) -> tuple[str, int]:
    lines: list[str] = []
    for u in units:
        if len(lines) + 3 > max_codes:
            break
        codes = mms.subtree(u.root)
        if len(codes) > max_unit:
            # keep the best-scoring codes, their parents (for the indentation
            # to make sense) and the path to the unspecified leaf
            keep = {c for c in sorted(codes, key=lambda c: -scores.get(c, 0.0))[:max_unit]}
            for c in list(keep):
                keep.update(mms.ancestors(c))
            keep.update(mms.path(u.default))
            codes = [c for c in codes if c in keep]
        tag = "   [background: mentioned only as history, a stable condition or a plan]" if u.background else ""
        for i, c in enumerate(codes):
            if len(lines) >= max_codes:
                break
            lines.append("  " * (len(mms.path(c)) - 1) + f"{c} {mms.nodes[c].title}" + (tag if i == 0 else ""))
    return "\n".join(lines), len(lines)
