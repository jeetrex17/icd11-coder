"""No-key coder: lexical retrieval plus the specificity rule from the brief.

> Gold is the most specific code the note supports.  A parent code does not
> count when a child fits, and an unspecified (.Z) code is right when the note
> does not give the detail.

The coder ranks whole subtrees and looks for details that distinguish
children. Without those details it uses the unspecified child if available,
or the category itself.

The same machinery feeds the model-backed path: ``analyse`` returns the
ranked subtrees and every code's score, which become the candidate list.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from .index import CodeIndex, Hit
from .languages import _normalise, expand_diagnosis
from .verification import verify
from .qualifiers import refine
from .mms import MMS
from .patient import DIABETES_CONTEXT, Patient, blood_pressure, fit, read_patient
from .rerank import rerank
from .text import NoteTerms, read_note, terms

SPEC_W = 0.5  # weight of "the note pins down a more specific child" against naming evidence
FAR_W = 0.3  # distinguishing words found away from the clause that names the diagnosis
SPEC_MIN = 2.0  # an unnamed, more specific leaf needs at least this much evidence ("left leg DVT" has about 2.3)
NAME_SHARE = 0.8  # nodes named about as strongly as the best one count as named
EXTRA_W = 3.0  # weight of phrases supplied by the extraction stage


# Check the original wording before tokenisation drops time units. A week
# mentioned elsewhere must not qualify a different number in the same note.
# Use letter boundaries for words adjoining digits. Han text has no word
# separator between the count, its unit and the rest of the sentence.
_GESTATION = (
    r"gestación|gestacional|gestação|ujauzito|гестаци[ия]|беременности|गर्भकाल|"
    r"ગર્ભાવધિ|গর্ভকাল|(?:ال)?(?:حملي|حمل)|gebelik|Schwangerschaft|gestazione|እርግዝና"
)
_GESTATION_FIELD = re.compile(rf"{_GESTATION}|gestation|胎龄|胎齡|孕周|妊娠", re.I)
_WEEK_UNIT = (
    r"周|週|胎龄|胎齡|孕周|妊娠|"
    rf"(?<![^\W\d])(?:{_GESTATION}|semanas?|semaines?|wiki|недел(?:я|и|ь|ю|е|ях|ей)|"
    r"सप्ताह|हफ़?्त[ेा]|અઠવાડિયા|সপ্তাহ|(?:ال)?(?:أسبوعا?|أسابيع)|hafta(?:lık)?|"
    r"(?:Schwangerschafts)?Wochen?|settiman[ae]|ሳምንት)(?![^\W\d])"
)
_YEARS = re.compile(
    r"(?:\b(?:miaka|aged|edad|idade|âge|возраст|yaş|Alter|età)|"
    r"(?<!गर्भ)(?:उम्र|आयु)|বয়স|ઉંમર|年龄|年齡|عمره?) *(?:[:：] *)?\d{2}(?!\d)|"
    r"(?<!\d)\d{2}[ -]*(?:岁|歲|(?:años?|anos?|ans?|лет|года?|"
    r"साल|वर्ष|વર્ષ|বছর|سنة|عام|yaşında|Jahre?|anni|ዓመት|years?|yrs?|y/?o)\b)", re.I,
)
_NEWBORN = re.compile(
    r"\b(?:newborn|neonate|preterm (?:infant|baby)|recién nacid[oa]|recém[- ]nascid[oa]|nouveau[- ]née?|"
    r"mtoto njiti|недоношенн\w*|новорожд[её]нн\w*|bebek|Frühgeborene\w*|neonat[oa])\b|"
    r"शिशु|नवजात|બાળક|નવજાત|শিশু|নবজাতক|早产儿|早產兒|新生儿|新生兒|خديج|مولود|ሕፃን", re.I,
)
_WEEK_COUNT = re.compile(
    r"\b(?:(before|less than) +)?(\d{2})(?= *(?:/ *40|w[0-6]d|gestation|"
    r"(?:-|\+[0-6] *|[0-6]/7 *|completed +)?(?:weeks?|wks?|w))\b)"
    r"|\b(?:gestation(?:al age)?|GA|preterm(?: at)?|born at|week|wk) *(?:[:=] *)?(\d{2})\b"
    r"(?![ -]*(?:years?|yrs?|y/?o|months?|days?)\b)"
    r"|(?:(\b(?:before|less than|antes de|menos de|avant|moins de|до|менее|prima di|unter)) +)?"
    rf"(?<!\d)(\d{{2}})(?= *(?:{_WEEK_UNIT}))"
    rf"|(?:{_WEEK_UNIT}) *(?:[:=：] *)?(\d{{2}})(?!\d)",
    re.I,
)
_WEEK_TITLE = re.compile(r"(?:(before|less than|at or after) )?(\d+) completed weeks\b")
_WEIGHT_CONTEXT = re.compile(r"\b(?:birth[ -]?weight|bw)\b|\b\d{3,4} *(?:g|grams?)\b", re.I)


def _week_evidence(note: str) -> tuple[set[int], set[int], set[int], set[int]]:
    standard, bounds, localized, newborn = set(), set(), set(), set()
    previous_newborn = False
    for sentence in re.split(r"[.!?;。！？।؟؛\n]+", _normalise(note)):
        birth = bool(_NEWBORN.search(sentence))
        # Carry the subject only into an explicit gestation field. A duration
        # or a pregnancy alone cannot establish that a baby was born.
        about_baby = birth or (previous_newborn and _GESTATION_FIELD.search(sentence))
        previous_newborn = birth
        for bound, after, before, upper, suffix, prefix in _WEEK_COUNT.findall(_YEARS.sub("#", sentence)):
            if bound or upper:
                bounds.add(int(after or suffix))
            elif suffix or prefix:
                value = int(suffix or prefix)
                localized.add(value)
                if about_baby:
                    newborn.add(value)
            else:
                standard.add(int(after or before))
    return standard, bounds, localized, newborn


def _measurement_supported(title: str, weeks: set[int], bounds: set[int], weight_context: bool) -> bool:
    # The same bare-number problem occurs with doses such as "500 mg".
    if "birth weight of newborn," in title and re.search(r"\d+g\b", title):
        return weight_context
    if "completed weeks" not in title:
        return True
    match = _WEEK_TITLE.search(title)
    if not match:
        return True
    limit = int(match[2])
    if match[1] in ("before", "less than"):
        return limit in bounds or any(w < limit for w in weeks)
    if match[1] == "at or after":
        return any(w >= limit for w in weeks)
    return limit in weeks


@dataclass
class Unit:
    """One subtree, with the leaf we would code."""

    root: str
    score: float  # best score over the unit's leaves
    best: str  # the leaf we would code
    default: str  # the leaf for "no further detail given"
    specific: str | None  # the leaf whose extra detail the note matches most, if any
    leaves: list[tuple[str, float]]  # scored leaves, best first
    alt: str | None = None  # the other level of detail: the unspecified leaf, or the best specific one
    background: bool = False  # every mention of this subtree is history, a stable comorbidity or a plan


@dataclass
class Analysis:
    note: NoteTerms
    patient: Patient
    hits: dict[str, Hit]  # every code the note touched
    units: list[Unit]
    added: list[str] = field(default_factory=list)  # subtrees added from outside retrieval
    residual: list[str] = field(default_factory=list)  # sibling of the top unspecified code

    def predict(self) -> list[str]:
        """Up to three category codes, best first."""
        us = self.units
        if not us:
            return []
        codes = [us[0].best]
        # The closest alternative is usually the same condition at the other
        # level of detail (specific vs unspecified).
        if us[0].alt and us[0].alt != codes[0]:
            codes.append(us[0].alt)
        for u in us[1:]:
            if len(codes) >= 3:
                break
            if u.best not in codes:
                codes.append(u.best)
        for code, _ in us[0].leaves:
            if len(codes) >= 3:
                break
            if code not in codes:
                codes.append(code)
        # When detail is uncertain, keep the adjacent residual before a
        # third, often unrelated, family.
        return list(dict.fromkeys(codes[:2] + self.residual + codes[2:]))[:3]


PROMOTE_AT = 2  # lexical subtrees kept ahead of the ones semantic retrieval found

class LocalCoder:
    def __init__(self, mms: MMS, index: CodeIndex, fallback: str = "QF4Z") -> None:
        self.mms = mms
        self.index = index
        # Used only when a note matches nothing at all; must be a valid leaf.
        self.fallback = mms.default_leaf(fallback) if not mms.is_leaf(fallback) else fallback

    def fit(self, code: str, patient: Patient) -> float:
        """How well a code suits the patient (age, sex, pregnancy)."""
        return fit(" ".join(self.mms.nodes[c].title for c in self.mms.path(code)), patient)

    def evidence(self, code: str, hit: Hit, query: Mapping[str, float], below: str) -> float:
        """Why this leaf rather than its siblings: the note names it, or it
        adds detail below ``below`` that the note supplies.  Word overlap is
        left out on purpose: the unspecified leaf shares those words."""
        return hit.name * CodeIndex.STRONG_W + SPEC_W * self.index.specificity(code, query, below)

    def named_in(self, nt: NoteTerms, code: str) -> list[tuple[int, bool]]:
        """Spans that contain a whole name (title or alias) of ``code``, with whether each is background."""
        names = [self.index.title_terms[self.index.pos[code]]] + self.index.alias_terms.get(code, [])
        out = []
        for si, span in enumerate(nt.spans):
            ts = {t for t, _ in span}
            if any(a and a <= ts for a in names):
                out.append((si, bool(nt.bg[si]) if si < len(nt.bg) else False))
        return out

    def background(self, nt: NoteTerms, code: str) -> bool:
        """True when the note names ``code`` only as history, a stable comorbidity or a plan ("Stable HTN on amlodipine", "PMH: asthma").

        A clause also counts as mentioning the code when it carries all its
        title words without the exact phrase ("generally disturbed sleep" for
        "Sleep disturbance"), so a plan sentence that repeats the phrase does
        not make the diagnosis background.
        """
        found = self.named_in(nt, code)
        if not found:
            return False
        title = self.index.title_terms[self.index.pos[code]]
        mentioned = [title] + [a for a in self.index.alias_terms.get(code, []) if a]
        for si, span in enumerate(nt.spans):
            if si < len(nt.bg) and nt.bg[si]:
                continue
            ts = {t for t, _ in span}
            if any(a <= ts for a in mentioned):
                return False
        return True

    def is_background(self, an: Analysis, code: str) -> bool:
        for u in an.units:
            if code == u.root or code.startswith(u.root):
                return u.background
        return False

    def deepest_common(self, codes: list[str]) -> str:
        paths = [self.mms.path(c) for c in codes]
        d = 0
        while d < min(len(p) for p in paths) and len({p[d] for p in paths}) == 1:
            d += 1
        return paths[0][d - 1]

    def _measurement_hits(self, note: str, nt: NoteTerms) -> dict[str, Hit]:
        """Restrict week-specific titles before selecting any subtree or alternative."""
        standard, bounds, localized, newborn = _week_evidence(note)
        # The threshold in a false-labour title cannot establish labour
        # from a localized week count alone.
        weeks = standard | localized if {"labour", "labor"} & nt.query.keys() else standard
        newborn_weeks = standard | newborn
        hits = self.index.score(nt)
        # The lexical tokenizer can drop numbers surrounded by non-Latin
        # words. Give confirmed counts ordinary word weight only for week
        # titles, leaving unrelated numerical matches and the query intact.
        if newborn:
            counts = {str(w): max(1.0, nt.query.get(str(w), 0.0)) for w in newborn}
            measured = self.index.score(replace(nt, query={**nt.query, **counts}))
            hits = hits | {
                c: h for c, h in measured.items()
                if "completed weeks" in self.mms.nodes[c].title
            }
        weight_context = bool(_WEIGHT_CONTEXT.search(note))
        return {
            code: hit for code, hit in hits.items()
            if _measurement_supported(
                self.mms.nodes[code].title,
                newborn_weeks if "newborn" in self.mms.nodes[code].title else weeks,
                bounds, weight_context,
            )
        }

    def analyse(self, note: str, extra: Iterable[str] = (), add: Iterable[str] = (), promote: Iterable[str] = ()) -> Analysis:
        """Rank every subtree the note touches, best first.

        ``extra`` are phrases from the extraction stage; they count like a
        diagnosis sentence.  ``add`` are codes the extraction stage believes
        in; their subtrees are appended if retrieval did not find them.
        ``promote`` are codes semantic retrieval found, best first: their
        subtrees go right behind the first ``PROMOTE_AT`` lexical ones, so
        they are inside the candidate list and not past its end.
        """
        nt = read_note(note)
        extra = [*extra, *self.derived(note, nt)]
        for phrase in extra:
            toks = terms(phrase)
            if toks:
                nt.spans.append([(t, EXTRA_W) for t in toks])
                for t in toks:
                    nt.query[t] = max(nt.query.get(t, 0.0), EXTRA_W)
        patient = read_patient(note)
        hits = self._measurement_hits(note, nt)
        by_root: dict[str, list[str]] = defaultdict(list)
        for code in hits:
            if self.mms.is_leaf(code):
                by_root[self.mms.root(code)].append(code)

        out: list[Unit] = []
        for root, codes in by_root.items():
            ranked = sorted(codes, key=lambda c: -hits[c].full * self.fit(c, patient))
            score = hits[ranked[0]].full * self.fit(ranked[0], patient)
            if self.mms.is_leaf(root):
                out.append(Unit(root, score, root, root, None, [(c, hits[c].full) for c in ranked]))
                continue
            # "Unspecified" is relative to the most specific node the note
            # actually names: for a note about atrial fibrillation that is
            # BC81.3, so the unspecified leaf is BC81.3Z, not BC81.Z.
            # The note "names" a node when a full title or alias of it occurs
            # in the note.  Everything named about as strongly as the best
            # ("asthma attack" names CA23.00, CA23.10 and CA23.30 alike) has a
            # common ancestor, and that is the level at which "no further
            # detail" means the unspecified leaf: CA23 -> CA23.32.
            named = [c for c in self.mms.subtree(root) if c in hits and hits[c].name > 0]
            if named:
                top = max(hits[c].name for c in named)
                named = [c for c in named if hits[c].name >= NAME_SHARE * top]
                # "leprosy reaction" names 1B20.2 and, inside it, 1B20 "Leprosy":
                # an ancestor whose whole name is part of a named descendant's
                # name is not named separately, and must not pull the level up
                words = self.index.title_terms
                named = [
                    c
                    for c in named
                    if not any(d != c and c in self.mms.path(d) and words[self.index.pos[c]] < words[self.index.pos[d]] for d in named)
                ]
                node = self.deepest_common(named)
            else:
                node = self.deepest_common(ranked[:3])
            default = self.mms.default_leaf(node)
            on_default = self.mms.path(default)

            # Detail counts when it sits with the diagnosis.  "Asthma." in one
            # sentence and "night cough" in another does not make it cough
            # variant asthma; "cough" is a symptom here.  But "This is
            # chickenpox, and it looks uncomplicated" puts the detail in the
            # next clause, so "with" means the same sentence.  Words from
            # other sentences count FAR_W as much.
            query = nt.plain
            anchors = [self.index.title_terms[self.index.pos[node]]] + self.index.alias_terms.get(node, [])
            home = [i for i, span in enumerate(nt.spans) if any(a and a <= {t for t, _ in span} for a in anchors)]
            if home and len(nt.sent) == len(nt.spans):
                same = {nt.sent[i] for i in home}
                near = {t for i, span in enumerate(nt.spans) if nt.sent[i] in same for t, _ in span}
                query = {t: w * (1.0 if t in near else FAR_W) for t, w in nt.plain.items()}

            def closeness(c: str) -> int:
                return sum(1 for a, b in zip(self.mms.path(c), on_default) if a == b)

            def d(c: str) -> float:
                return self.evidence(c, hits.get(c, Hit(c, 0.0, 0.0, 0.0)), query, node) * self.fit(c, patient)

            # A leaf is "more specific" only if the note supplies detail that
            # tells it apart and nothing in the note contradicts it.  Among
            # equals, the one closest to the unspecified branch wins: the note
            # said nothing about allergy, so "asthma attack" is CA23.30.
            specific = max(
                (
                    c
                    for c in ranked
                    if c != default
                    and node in self.mms.path(c)
                    and (d(c) >= SPEC_MIN or hits[c].name > 0 if c in hits else False)
                    and not self.index.contradicted(c, nt.query, node)
                ),
                key=lambda c: (round(d(c), 1), closeness(c), -ranked.index(c)),
                default=None,
            )
            # When the default is a leaf, it wins ties.  When it is the
            # category itself (no child means "no further detail"), its naming
            # evidence is the ancestor's, which every child shares: then any
            # uncontradicted distinguishing detail in the note picks a child.
            bar = d(default) if self.mms.is_leaf(default) else 0.0
            best = specific if specific and d(specific) >= bar else default
            alt = default if best != default else specific  # the same condition, other level of detail
            # Filtering out other week counts can widen the common ancestor.
            # Keep the unspecified sibling of the supported week as the alternative.
            if best != default and "completed weeks" in self.mms.nodes[best].title:
                alt = self.mms.unspecified_child(self.mms.parent[best]) or default
            out.append(Unit(root, score, best, default, specific, [(c, hits[c].full) for c in ranked], alt))
        out.sort(key=lambda u: -u.score)
        for u in out:
            u.background = self.background(nt, u.root)

        added: list[str] = []
        seen = {u.root for u in out}
        floor = out[-1].score * 0.5 if out else 1.0
        for code in add:
            code = self.mms.clean(code)
            if code is None:
                continue
            root = self.mms.root(code)
            if root in seen:
                continue
            seen.add(root)
            leaves = self.mms.leaves(root)
            target = code if self.mms.is_leaf(code) else self.mms.default_leaf(code)
            out.append(Unit(root, floor * 0.9, target, self.mms.default_leaf(root), None, [(c, 0.0) for c in leaves]))
            added.append(root)

        front: list[Unit] = []
        for code in promote:
            code = self.mms.clean(code)
            if code is None:
                continue
            root = self.mms.root(code)
            if any(u.root == root for u in front):
                continue
            unit = next((u for u in out if u.root == root), None)
            if unit is None:
                target = code if self.mms.is_leaf(code) else self.mms.default_leaf(code)
                unit = Unit(root, 0.0, target, self.mms.default_leaf(root), None, [(c, 0.0) for c in self.mms.leaves(root)])
                unit.background = self.background(nt, root)
                added.append(root)
            front.append(unit)
        if front:
            rest = [u for u in out if all(u is not f for f in front)]
            head = [u for u in out[:PROMOTE_AT] if any(u is f for f in front)]  # already at the top: stays there
            front = [f for f in front if all(f is not h for h in head)]
            lead = [u for u in out[:PROMOTE_AT] if all(u is not f for f in front)]
            out = lead + front + [u for u in rest if all(u is not item for item in lead)]
        residual = self.mms.residual_twin(out[0].best) if out and self.mms.is_unspecified(out[0].best) else []
        return Analysis(nt, patient, hits, out, added, residual)

    def derived(self, note: str, nt: NoteTerms) -> list[str]:
        """Code titles the note implies without saying them.

        Blood-pressure readings decide between the hypertension codes (both
        numbers high is BA00.0, systolic only BA00.2); a low sugar in a
        patient on diabetes treatment is 5A21, not 5A41.  Only applied when
        retrieval already brought the family up, so a high reading on its own
        never codes hypertension.
        """
        out: list[str] = []
        q = nt.query
        if any(t in q for t in ("hypertension", "htn", "hypertensive", "bp")):
            readings = blood_pressure(note)
            sys_hi = any(s >= 140 for s, _ in readings)
            dia_hi = any(d >= 90 for _, d in readings)
            if sys_hi and dia_hi:
                out.append("combined diastolic and systolic hypertension")
            elif sys_hi:
                out.append("isolated systolic hypertension")
            elif dia_hi:
                out.append("isolated diastolic hypertension")
        hypo = any(t in q for t in ("hypoglycaemia", "hypoglycemia", "hypo"))
        if hypo and DIABETES_CONTEXT.search(note):
            out.append("hypoglycaemia in the context of diabetes mellitus")
        return out

    def units(self, note: str, limit: int | None = None) -> list[Unit]:
        """Every subtree the note touches, best first."""
        us = self.analyse(note).units
        return us[:limit] if limit else us

    def predict(self, note: str, extra: Iterable[str] = ()) -> list[str]:
        text = expand_diagnosis(note)
        choices = verify(text, self.predict_analysis(self.analyse(text, extra)), self)
        return refine(text, choices, self.mms)

    def predict_analysis(self, analysis: Analysis) -> list[str]:
        return rerank(analysis, self.index) or [self.fallback]
