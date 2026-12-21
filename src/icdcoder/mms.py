"""The ICD-11 MMS code list and its hierarchy.

``data/mms-2026-01.json`` lists every code that scores.  Codes nest by string
prefix: ``CA23.30`` -> ``CA23.3`` -> ``CA23``.  The ``leaf`` flag in the file
agrees with that rule for every row (``tests/test_mms.py`` checks it), so the
tree is derived here instead of shipped.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


# Same as score.py: a postcoordinated cluster is scored by its stem.
STEM = re.compile(r"[&/]")

# Suffixes of residual categories.  "Z" is "unspecified", "Y" is "other
# specified"; the file's ``residual`` flag covers both.
UNSPECIFIED_SUFFIX = "Z"

_WORDS = re.compile(r"[a-z]+")


def _fold(w: str) -> str:
    """Crude plural fold for comparing titles ("infections" = "infection")."""
    return w if w.endswith("ss") else w.rstrip("s")

# Words a child adds that stand for "this level, no further detail".
# What an "unspecified" qualifier is about: "site unspecified", "type unknown"
LEVEL_WORDS = frozenset(
    "site type cause level part stage side aetiology etiology severity extent approach episode nature source "
    "agent organism behaviour behavior degree pattern form kind".split()
)
UNSPECIFIED_TITLE = re.compile(r"unspecif|not specified|unknown|\bnos\b", re.IGNORECASE)
DEFAULT_TITLE = re.compile(
    r"unspecif|not specified|without specif|uncomplicat|without complications?|"
    r"not known if|not otherwise|\bnos\b|unknown|no complications?",
    re.IGNORECASE,
)


def normalize(code: str) -> str | None:
    """Return ``code`` the way score.py will see it, or None if it is unusable."""
    if not isinstance(code, str):
        return None
    return STEM.split(code.strip())[0].strip().upper() or None


@dataclass(frozen=True)
class Node:
    code: str
    title: str
    chapter: str
    leaf: bool
    residual: bool


class MMS:
    """Every valid code, with parent/child links and a few convenience walks."""

    def __init__(self, rows: list[dict]) -> None:
        self.nodes: dict[str, Node] = {}
        self.parent: dict[str, str] = {}
        self.children: dict[str, tuple[str, ...]] = {}
        kids: dict[str, list[str]] = defaultdict(list)

        for r in rows:
            code = normalize(r["code"])
            if code is None or code in self.nodes:
                continue
            self.nodes[code] = Node(
                code=code,
                title=r["title"],
                chapter=r["chapter"],
                leaf=bool(r["leaf"]),
                residual=bool(r["residual"]),
            )

        for code in self.nodes:
            p = code[:-1].rstrip(".")
            if p in self.nodes:
                self.parent[code] = p
                kids[p].append(code)
        self.children = {p: tuple(sorted(c)) for p, c in kids.items()}

    @classmethod
    def load(cls, path: str | Path) -> MMS:
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def __contains__(self, code: str) -> bool:
        return code in self.nodes

    def __len__(self) -> int:
        return len(self.nodes)

    # -- validity -----------------------------------------------------------------

    def clean(self, code: str) -> str | None:
        """Normalize ``code`` and return it only if it is a valid category."""
        c = normalize(code)
        return c if c is not None and c in self.nodes else None

    # -- tree walks ---------------------------------------------------------------

    def is_leaf(self, code: str) -> bool:
        return not self.children.get(code)

    def ancestors(self, code: str) -> list[str]:
        """Nearest first, up to the depth-1 code."""
        out = []
        p = self.parent.get(code)
        while p is not None:
            out.append(p)
            p = self.parent.get(p)
        return out

    def root(self, code: str) -> str:
        """The depth-1 code that ``code`` sits under (itself if depth 1)."""
        a = self.ancestors(code)
        return a[-1] if a else code

    def path(self, code: str) -> list[str]:
        """Depth-1 code first, ``code`` last."""
        return [*reversed(self.ancestors(code)), code]

    def subtree(self, code: str) -> list[str]:
        """``code`` and all its descendants in pre-order."""
        out = [code]
        for k in self.children.get(code, ()):
            out.extend(self.subtree(k))
        return out

    def leaves(self, code: str) -> list[str]:
        return [c for c in self.subtree(code) if self.is_leaf(c)]

    # -- residual categories ------------------------------------------------------

    def is_unspecified(self, code: str) -> bool:
        """The code that means "<parent title>, no further detail".

        Usually a residual ending in Z.  Some families have no such code and
        say it in words instead: CA07.0 "Acute upper respiratory infection,
        site unspecified" under CA07 "Acute upper respiratory infections of
        multiple and unspecified sites".  That counts when the child's title
        is its parent's plus only words about what is left unspecified -- not
        "Adenocarcinoma of small intestine, site unspecified", which adds a type.
        """
        n = self.nodes[code]
        if n.residual and code.endswith(UNSPECIFIED_SUFFIX):
            return True
        p = self.parent.get(code)
        if p is None or not UNSPECIFIED_TITLE.search(n.title):
            return False
        added = {_fold(w) for w in _WORDS.findall(n.title.lower())} - {_fold(w) for w in _WORDS.findall(self.nodes[p].title.lower())}
        return added <= LEVEL_WORDS

    def unspecified_child(self, code: str) -> str | None:
        """The child that means "<title>, unspecified", if there is one."""
        for k in self.children.get(code, ()):
            if self.is_unspecified(k):
                return k
        return None

    def residual_twin(self, code: str) -> list[str]:
        """The "other specified" sibling of an "unspecified" code, or the other way round."""
        if code not in self.nodes or not self.nodes[code].residual or code[-1] not in "YZ":
            return []
        twin = code[:-1] + ("Y" if code[-1] == "Z" else "Z")
        return [twin] if twin in self.nodes and self.is_leaf(twin) else []

    def default_leaf(self, code: str) -> str:
        """The code to use when the note gives no further detail than ``code``.

        Descends while a child *means* "this, no further detail": the
        unspecified (Z) child, or a child whose added words say so ("Gout
        without specification whether primary or secondary" under Gout).
        Only the words a child adds over its parent count: under "Unspecified
        asthma" all three children start with "Unspecified", and "with
        exacerbation" is not a default.

        Where no child does, ``code`` itself is the most specific code such a
        note supports and is returned as is: every category in the release
        scores, and ``5B81.0 Obesity due to energy imbalance`` (only classes
        under it) or ``MA12`` (only "other specified") is the right answer
        for a note that says no more than their title.  An "other specified"
        child is never a default: it claims the note named something.
        """
        cur = code
        while not self.is_leaf(cur):
            nxt = self._default_child(cur)
            if nxt is None:
                break
            cur = nxt
        return cur

    def _default_child(self, code: str) -> str | None:
        kids = self.children[code]
        z = self.unspecified_child(code)
        if z is not None:
            return z
        # raw words, not terms(): "without" is a stop word for retrieval but
        # it is exactly what makes "Mumps without complication" a default
        parent_words = set(_WORDS.findall(self.nodes[code].title.lower()))
        for k in kids:
            added = " ".join(w for w in _WORDS.findall(self.nodes[k].title.lower()) if w not in parent_words)
            if DEFAULT_TITLE.search(added):
                return k
        return None

    def unspecified_above(self, code: str) -> str | None:
        """The nearest "unspecified" leaf up the chain from ``code``: the usual
        second guess when ``code`` is a specific leaf."""
        for anc in self.ancestors(code):
            z = self.unspecified_child(anc)
            if z is not None:
                return z
        return None

    def label(self, code: str) -> str:
        """Code plus enough of its path to show where it sits: ``CA23 > CA23.3 > CA23.30 ...``."""
        return " > ".join(self.nodes[c].title for c in self.path(code)) if len(self.path(code)) > 1 else self.nodes[code].title

    def outline_line(self, code: str) -> str:
        return f"{code} {self.nodes[code].title}"
