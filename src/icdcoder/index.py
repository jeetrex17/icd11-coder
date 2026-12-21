"""Lexical index over the code list: BM25 on titles, aliases and ancestry.

Every code is a document made of its own text (title, plus any aliases) and,
at a lower weight, the titles of its ancestors.  That way a note about
"pneumonia" reaches ``CA40.0Z`` through ``CA40`` even though only ``CA40``
says "pneumonia" at the top, and the "own" score can still tell which level
of the tree the note actually pins down.

On top of BM25, a code is rewarded when the note contains a *phrase* from its
title or aliases: "acute tonsillitis" matching ``CA03`` in sequence is worth
far more than the two words turning up somewhere in the note.

Two kinds of evidence are kept apart.  *Naming* evidence is a full title or
alias of the code (or of one of its ancestors) appearing in the note: the
note says "asthma", and ``CA23`` is Asthma.  Everything else -- single words
and partial phrases -- is supporting evidence and is scaled down.  Without
that split, "asthma attack" lost to "Condition after acute angle-closure
glaucoma attack" on the strength of "attack" and "after", two words that are
rare in code titles and therefore carry a high IDF.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .mms import MMS
from .text import NoteTerms, terms


# Words that rule each other out.  "acute" in a note contradicts "chronic"
# in a title, and so on; a leaf whose added word is contradicted this way is
# not supported by the note.
ANTONYMS: dict[str, frozenset[str]] = {}
for _group in (
    ("acute", "subacute", "chronic"),
    ("primary", "secondary"),
    ("left", "right"),
    ("bilateral", "unilateral"),
    ("uncomplicated", "complicated"),
    ("bacterial", "viral", "fungal", "parasitic", "protozoal"),
    ("adult", "child", "infant", "neonatal", "adolescent", "childhood"),
    ("male", "female"),
    ("upper", "lower"),
    ("early", "late"),
    ("benign", "malignant"),
    ("mild", "moderate", "severe"),
    ("anterior", "posterior"),
    ("medial", "lateral"),
    ("proximal", "distal"),
    ("congenital", "acquired"),
    ("infectious", "noninfectious"),
    ("invasive", "noninvasive"),
    ("active", "latent", "inactive"),
    ("generalised", "localised"),
    ("unilateral", "bilateral"),
    ("first", "second", "third", "fourth"),
    ("solitary", "multiple"),
    ("superficial", "deep"),
    ("temporary", "permanent"),
    ("partial", "complete", "total"),
    ("hypo", "hyper"),
):
    for _t in _group:
        ANTONYMS[_t] = frozenset(_group) - {_t}


def codes_sorted(mms: MMS) -> list[str]:
    return sorted(mms.nodes)


@dataclass
class Hit:
    code: str
    full: float  # everything along the path: used to rank subtrees
    name: float  # naming evidence in the code's own text
    support: float  # word overlap and partial phrases in the code's own text


# Title patterns whose meaning notes express in other words.  For a code
# matching one, variants are built on every name of its ancestors, so
# "Unspecified asthma with exacerbation" also answers to "asthma attack".
TAILS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\bwithout complications?\b|\buncomplicated\b", re.I), ("uncomplicated {a}", "{a} without complications")),
    (re.compile(r"\bwith (?:acute )?exacerbation\b", re.I), ("{a} attack", "{a} exacerbation", "exacerbation of {a}", "acute exacerbation of {a}", "{a} flare")),
    (re.compile(r"\bwith complications?\b", re.I), ("complicated {a}", "{a} with complications")),
    (re.compile(r"\bwith status asthmaticus\b", re.I), ("{a} status asthmaticus", "status asthmaticus")),
)


class CodeIndex:
    TITLE_W = 3.0
    ALIAS_W = 2.0
    ANCESTOR_W = (0.6, 0.3)  # parent, grandparent
    K1 = 1.4
    B = 0.6
    DF_MAX = 0.25  # a term in more than this share of codes carries no signal
    COMMON_SHARE = 0.6  # a title term in this share of siblings does not distinguish them
    MAX_GRAM = 5
    PHRASE_W = 1.2  # per token of a matched phrase, scaled by idf
    FULL_W = 1.5  # when the whole title or alias matched
    PHRASE_DECAY = (0.5, 0.25)  # a phrase on an ancestor, seen from a descendant
    STRONG_W = 1.0  # naming evidence
    WEAK_W = 0.45  # word overlap and partial phrases

    def __init__(self, mms: MMS, aliases: Mapping[str, Iterable[str]] | None = None) -> None:
        self.mms = mms
        aliases = aliases or {}
        codes = sorted(mms.nodes)
        self.codes = codes
        self.pos = {c: i for i, c in enumerate(codes)}
        n = len(codes)

        aliases = self._compound(mms, aliases)
        own: list[dict[str, float]] = []
        ctx: list[dict[str, float]] = []
        titles: list[set[str]] = []  # title words only, no aliases
        phrases: list[list[tuple[str, ...]]] = []
        for c in codes:
            title = tuple(terms(mms.nodes[c].title))
            titles.append(set(title))
            phr = [title] + [tuple(terms(a)) for a in aliases.get(c, ())]
            phrases.append([p for p in phr if p])
            d: dict[str, float] = defaultdict(float)
            for p in phr:
                for t in p:
                    # A week threshold in an alias can match as a phrase,
                    # but its number alone cannot name the diagnosis.
                    if p is not title and t.isdigit() and "completed" in p and "week" in p:
                        continue
                    d[t] += self.TITLE_W if p is title else self.ALIAS_W
            own.append(dict(d))
            x: dict[str, float] = defaultdict(float)
            for dist, anc in enumerate(mms.ancestors(c)):
                if dist >= len(self.ANCESTOR_W):
                    break
                j = self.pos[anc]
                for t, v in own[j].items():
                    x[t] += v * self.ANCESTOR_W[dist] / self.TITLE_W
            ctx.append(dict(x))
        self.own_terms = own
        self.ctx_terms = ctx

        # Terms a code adds that no ancestor has, and that its siblings do not
        # have either: what "more specific" means.  "knee" tells OA-of-knee
        # apart from OA-of-hip but not primary from post-traumatic.  Title
        # words only: an alias put on a parent ("impaired fasting glucose" on
        # 5A40) must not hide what its children add.
        # Alias words get one more subtraction: an ancestor's *alias* words.  A
        # compound alias on a child ("leg DVT" on BD71.4) repeats the parent's
        # name ("DVT" on BD71), and the parent's name does not tell the child
        # apart.  Title words are not touched by this, so an alias put on a
        # parent ("impaired fasting glucose" on 5A40) cannot hide what its
        # children's titles add.
        self.title_terms: list[set[str]] = titles
        self.disc_terms: list[frozenset[str]] = []
        for i, c in enumerate(codes):
            seen: set[str] = set()
            parent_names: set[str] = set()
            for anc in mms.ancestors(c):
                seen.update(titles[self.pos[anc]])
                parent_names.update(set(own[self.pos[anc]]) - titles[self.pos[anc]])
            p = mms.parent.get(c)
            if p is not None:
                sibs = mms.children[p]
                if len(sibs) > 1:
                    # shared by most siblings, so not what tells this one apart
                    # (one sibling may spell out "Human immunodeficiency virus"
                    # where the others say "HIV")
                    count: Counter[str] = Counter(t for k in sibs for t in titles[self.pos[k]])
                    seen |= {t for t, n in count.items() if n >= self.COMMON_SHARE * len(sibs)}
            self.disc_terms.append(frozenset((titles[i] | (set(own[i]) - parent_names)) - seen))

        postings: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
        df: Counter[str] = Counter()
        for i in range(n):
            for t in set(own[i]) | set(ctx[i]):
                postings[t].append((i, own[i].get(t, 0.0), ctx[i].get(t, 0.0)))
                df[t] += 1
        self.idf = {
            t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items() if d <= self.DF_MAX * n
        }
        self.postings = {t: p for t, p in postings.items() if t in self.idf}

        self.own_len = [sum(d.values()) for d in own]
        self.tot_len = [sum(own[i].values()) + sum(ctx[i].values()) for i in range(n)]
        self.avg_own = sum(self.own_len) / n
        self.avg_tot = sum(self.tot_len) / n

        # A code titled like its parent plus ", unspecified" (EK00.Z "Allergic
        # contact dermatitis, unspecified") or plus a word the tokenizer drops
        # (1B20.20 "Type I leprosy reaction" under "Leprosy reactions") must not
        # count as being *named* when the note says the parent's name: after the
        # stop word removal its title is the parent's.
        residual_echo: dict[str, list[tuple[str, ...]]] = {}
        for c in codes:
            p = mms.parent.get(c)
            if p is not None:
                t = tuple(terms(mms.nodes[c].title))
                if set(t) <= titles[self.pos[p]]:
                    residual_echo.setdefault(c, []).append(t)

        # Phrase index: every n-gram of every title and alias, plus a lookup
        # for one-word titles and aliases ("Asthma").
        self.grams: dict[tuple[str, ...], list[tuple[int, float]]] = defaultdict(list)
        self.full: set[tuple[int, tuple[str, ...]]] = set()
        self.single: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, phr in enumerate(phrases):
            for p in phr:
                if p in residual_echo.get(codes[i], ()):  # "Parent title, unspecified": the parent's name, not a new one
                    continue
                self.full.add((i, p))
                if len(p) == 1:
                    self.single[p[0]].append((i, self.idf.get(p[0], 0.5)))
                for start in range(len(p)):
                    for end in range(start + 2, min(len(p), start + self.MAX_GRAM) + 1):
                        g = p[start:end]
                        mid = sum(self.idf.get(t, 0.5) for t in g) / len(g)
                        self.grams[g].append((i, mid))

        # term sets of every name (alias) of a code, to find the clause that names it
        self.alias_terms: dict[str, list[set[str]]] = {c: [set(terms(a)) for a in aliases.get(c, ())] for c in codes}

        self.leaves_by_root: dict[str, list[str]] = defaultdict(list)
        for c in codes:
            if mms.is_leaf(c):
                self.leaves_by_root[mms.root(c)].append(c)

    @staticmethod
    def _compound(mms: MMS, aliases: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
        """Aliases plus the TAILS variants built on the names of a code's ancestors."""
        out: dict[str, list[str]] = {c: list(a) for c, a in aliases.items()}
        for c in codes_sorted(mms):
            for pattern, forms in TAILS:
                if not pattern.search(mms.nodes[c].title):
                    continue
                bases = [mms.nodes[a].title for a in mms.ancestors(c)] + list(aliases.get(c, ()))
                bases += [x for a in mms.ancestors(c) for x in aliases.get(a, ())]
                for b in bases:
                    b = re.sub(r"^(?:unspecified|other specified)\s+", "", b, flags=re.I)
                    for form in forms:
                        alias = form.format(a=b.lower())
                        if alias not in out.setdefault(c, []):
                            out[c].append(alias)
        return out

    # -- scoring -------------------------------------------------------------------

    def _sat(self, tf: float, length: float, avg: float) -> float:
        if tf <= 0:
            return 0.0
        return tf * (self.K1 + 1) / (tf + self.K1 * (1 - self.B + self.B * length / avg))

    def _bm25(self, query: Mapping[str, float]) -> tuple[dict[int, float], dict[int, float]]:
        full: dict[int, float] = defaultdict(float)
        own: dict[int, float] = defaultdict(float)
        for t, qw in query.items():
            idf = self.idf.get(t)
            if not idf:
                continue
            for i, ow, cw in self.postings.get(t, ()):
                if ow:
                    own[i] += qw * idf * self._sat(ow, self.own_len[i], self.avg_own)
                full[i] += qw * idf * self._sat(ow + cw, self.tot_len[i], self.avg_tot)
        return full, own

    def _phrases(self, spans: list[list[tuple[str, float]]]) -> tuple[dict[int, float], dict[int, float]]:
        """(naming, partial) phrase bonus per code; longest non-overlapping matches only."""
        found: dict[int, list[tuple[int, int, int, float, bool]]] = defaultdict(list)
        for si, span in enumerate(spans):
            toks = [t for t, _ in span]
            ws = [w for _, w in span]
            for i in range(len(toks)):
                for ci, mid in self.single.get(toks[i], ()):
                    found[ci].append((si, i, i + 1, self.PHRASE_W * mid * ws[i] * self.FULL_W, True))
                for n in range(2, min(self.MAX_GRAM, len(toks) - i) + 1):
                    g = tuple(toks[i : i + n])
                    for ci, mid in self.grams.get(g, ()):
                        whole = (ci, g) in self.full
                        b = self.PHRASE_W * n * mid * min(ws[i : i + n]) * (self.FULL_W if whole else 1.0)
                        found[ci].append((si, i, i + n, b, whole))
        strong: dict[int, float] = {}
        partial: dict[int, float] = {}
        for ci, ms in found.items():
            # longest first, and no two matches on the same words *of the same
            # clause* (a match in one sentence never overlaps one in another)
            ms.sort(key=lambda m: (-(m[2] - m[1]), -m[0]))
            taken: list[tuple[int, int, int]] = []
            for si, s, e, b, whole in ms:
                if any(si == tj and s < te and ts < e for tj, ts, te in taken):
                    continue
                taken.append((si, s, e))
                d = strong if whole else partial
                d[ci] = d.get(ci, 0.0) + b
        return strong, partial

    def _propagate(self, bonus: dict[int, float], decay: tuple[float, ...]) -> dict[int, float]:
        """A phrase on an ancestor reaches its descendants, attenuated by distance."""
        out = dict(bonus)
        for i, b in bonus.items():
            depth = len(self.mms.path(self.codes[i]))
            for c in self.mms.subtree(self.codes[i])[1:]:
                d = len(self.mms.path(c)) - depth - 1
                if d < len(decay):
                    j = self.pos[c]
                    out[j] = out.get(j, 0.0) + b * decay[d]
        return out

    def score(self, note: NoteTerms) -> dict[str, Hit]:
        """Hits for every code the note touches.

        ``full`` carries naming evidence down the tree undiluted, so that a
        leaf whose ancestor was named ("DVT" -> BD71 -> BD71.4) ranks its
        subtree as high as the naming deserves; which leaf to pick inside the
        subtree is then decided on each leaf's own ``name`` and ``support``.
        """
        bm25_full, bm25_own = self._bm25(note.query)
        strong, partial = self._phrases(note.spans)
        strong_down = self._propagate(strong, (1.0, 1.0))
        partial_down = self._propagate(partial, self.PHRASE_DECAY)
        out = {}
        for i in set(bm25_full) | set(strong) | set(partial) | set(partial_down):
            full = strong_down.get(i, 0.0) * self.STRONG_W + (bm25_full.get(i, 0.0) + partial_down.get(i, 0.0)) * self.WEAK_W
            out[self.codes[i]] = Hit(self.codes[i], full, strong.get(i, 0.0), bm25_own.get(i, 0.0) + partial.get(i, 0.0))
        return out

    def contradicted(self, code: str, query: Mapping[str, float], below: str | None) -> bool:
        """True when a word a code adds has an antonym affirmed in the note:
        "Chronic cervical lymphadenitis" is not supported by a note that says
        "acute", however well "cervical" matches."""
        path = self.mms.path(code)
        start = path.index(below) + 1 if below in path else 1
        for c in path[start:]:
            for t in self.disc_terms[self.pos[c]]:
                if t in query:
                    continue
                if any(a in query for a in ANTONYMS.get(t, ())):
                    return True
        return False

    def specificity(self, code: str, query: Mapping[str, float], below: str | None = None) -> float:
        """How much of the query is pinned down by terms this code adds over its ancestors.

        Zero means the note says nothing that distinguishes this code from its
        siblings, which is exactly the case where the unspecified code is right.
        Only levels strictly below ``below`` count: terms of an ancestor are
        shared by all of its descendants and cannot choose between them.
        """
        s = 0.0
        path = self.mms.path(code)
        start = path.index(below) + 1 if below in path else 1  # never the subtree root
        for c in path[start:]:
            for t in self.disc_terms[self.pos[c]]:
                qw = query.get(t)
                if qw:
                    s += qw * self.idf.get(t, 0.0)
        return s
