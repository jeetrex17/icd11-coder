"""Check title polarity and specificity after local ranking."""

from __future__ import annotations
import re
from functools import lru_cache
from .text import read_note, terms, generic_weight
from .languages import follows_background
from .verification import HEADER, UNCERTAIN

PAIR = re.compile(r"(.+) (with|without) (.+)", re.I)
AMBIG = re.compile(
    r"\?|\b(?:unrelated|independent of|years ago|pending|possible|suspected|excluded|unclear|rule[ds]? out|hypothetical|risk of|unlikely|resolved|never|previous|prior|formerly|initial|earlier|if|might|may|consider|likely|query|ddx|plan|pmh|fhx|history|mother|father|family|relative|education|brother|sister)\b",
    re.I,
)
VARIANTS = {
    "cyclical": "cyclic",
    "internum": "internal",
    "externum": "external",
    "interna": "internal",
    "externa": "external",
}


def words(label):
    return frozenset(VARIANTS.get(t, t) for t in terms(label))


def normalize(label):
    # Preserve all function words, especially "with", "without", and "not".
    return " ".join(label.casefold().split())


@lru_cache(maxsize=1)
def exact_titles(mms):
    table = {}
    for code, node in mms.nodes.items():
        key = normalize(node.title)
        if len(key.split()) >= 2:
            table[key] = code if key not in table else None
    return table


def polarity(text, first, mms):
    match = PAIR.fullmatch(mms.nodes[first].title)
    if not match:
        return None
    stem, sign, end = match.groups()
    opposite = "with" if sign == "without" else "without"
    expected = f"{stem} {opposite} {end}"
    p = mms.parent.get(first)
    twin = next(
        (c for c in mms.children.get(p, ()) if mms.nodes[c].title == expected), None
    )
    if not twin:
        return None
    tail = set(terms(end))
    evidence = [s for s in re.split(r"[.\n;!]", text) if tail <= words(s)]
    if not tail or not evidence or any(AMBIG.search(s) for s in evidence):
        return None
    n = read_note(text)
    active = [
        {t for t, w in span if w >= generic_weight(t)}
        for span, bg in zip(n.spans, n.bg)
        if not bg
    ]
    if not active or len(set(terms(stem)) & set.union(*active)) < 2:
        return None
    # A complication in a different sentence may have a different cause.
    if opposite == "with" and not any(
        normalize(expected) in normalize(s)
        or re.search(
            r"\b(?:attributed to|part of|caused by|secondary to|due to) (?:this|the same) (?:condition|illness|disease|episode)\b",
            s,
            re.I,
        )
        for s in evidence
    ):
        return None
    if opposite == "with" and not set(terms(stem)) <= set.union(*active):
        return None
    present = any(tail <= clause for clause in active)
    absent = bool(
        re.search(
            r"\b(?:no|without|no evidence of)\s+" + re.escape(end) + r"\b", text, re.I
        )
    )
    if (opposite == "with" and present and not absent) or (
        opposite == "without" and absent and not present
    ):
        return twin
    return None


def equivalent(label, target):
    if re.search(
        r"\b(?:without|with|not|other|unspecified|except|excluding)\b", label, re.I
    ):
        return False
    v = words(label)
    if v == target or ("-induced " in label and v - {"induced"} == target):
        return True
    return any(words(part) == target for part in label.split(" or "))


def _unspecified_type(raw, text, first, mms):
    # "Other specified" requires a stated subtype. Some alternatives are
    # separate root categories, so default_leaf cannot find the sibling.
    name = normalize(raw)
    if normalize(
        mms.nodes[first].title
    ) == name + ", other specified type" and not re.search(
        r"\b(?:types?\s*(?:[12]|ii?|one|two)|t[12]dm|gestational)\b", text, re.I
    ):
        return exact_titles(mms).get(name + ", type unspecified")
    return None


def focused(text, first, mms):
    matches = list(HEADER.finditer(text))
    if not matches:
        raw = text.rstrip().rstrip(".")
        if mms.nodes[first].title.endswith(", other specified type"):
            code = exact_titles(mms).get(normalize(raw))
            if code:
                return mms.default_leaf(code)
        return _unspecified_type(raw, text, first, mms)
    if len(matches) != 1:
        return None
    raw = matches[0][1].strip()
    if UNCERTAIN.search(raw.split(",")[0]) or AMBIG.search(raw):
        return None
    code = _unspecified_type(raw, text, first, mms) or exact_titles(mms).get(
        normalize(raw)
    )
    if code and first not in mms.subtree(code):
        return mms.default_leaf(code)
    p = mms.parent.get(first)
    if not p:
        return None
    phrase = raw.split("(")[0].strip()
    target = words(phrase)
    title = words(mms.nodes[p].title) - {"certain"}
    if (
        mms.default_leaf(p) == p
        and len(title) >= 2
        and title <= target
        and not (words(mms.nodes[first].title) - title) & read_note(text).query.keys()
    ):
        return p
    if UNCERTAIN.search(raw):
        return None
    clause = re.split(r"\s+associated with\s+", phrase, flags=re.I)[0]
    tokens = terms(mms.nodes[p].title)
    acronym = "".join(t[0] for t in tokens).upper()
    if len(acronym) >= 3 and clause.startswith(acronym + ","):
        clause = mms.nodes[p].title + clause[len(acronym) :]
    elif "," in clause:
        return None
    target = words(clause)
    if len(target) < 2:
        return None
    hits = [
        c for c in mms.leaves(mms.root(first)) if equivalent(mms.nodes[c].title, target)
    ]
    return hits[0] if len(hits) == 1 else None


def refine(text, codes, mms):
    if not codes:
        return []
    for marker in HEADER.finditer(text):
        prefix = text[: marker.start()]
        context = re.split(r"[.\n;!?]", prefix)[-1]
        if (
            follows_background(prefix)
            or AMBIG.search(context)
            or UNCERTAIN.search(context)
        ):
            return list(codes)
    first = codes[0]
    preferred = focused(text, first, mms) or polarity(text, first, mms)
    # Only narrow an already selected family-history category. A relative's
    # condition alone cannot displace the patient's current diagnosis.
    if (
        preferred is None
        and mms.nodes[first].title
        == "Family history of malignant neoplasm, unspecified"
    ):
        site = re.search(
            r"(?:^|[.!;\n])\s*(?:reason for visit:\s*)?family history of (\w+) cancer(?=[.,;\n]|$)",
            text,
            re.I,
        )
        if site:
            preferred = exact_titles(mms).get(
                "family history of malignant neoplasm of " + site[1].lower()
            )
    if preferred is None:
        return list(codes)
    # Remove exact opposites of the corrected title, including its parent
    # if we descended to the default leaf (e.g. a migraine with aura).
    rejected = set()
    for node in mms.path(preferred):
        match = PAIR.fullmatch(mms.nodes[node].title)
        if match:
            stem, sign, end = match.groups()
            opposite = "with" if sign == "without" else "without"
            for sibling in mms.children.get(mms.parent.get(node), ()):
                if mms.nodes[sibling].title == f"{stem} {opposite} {end}":
                    rejected.update(mms.subtree(sibling))
    return [preferred, *(c for c in codes if c != preferred and c not in rejected)][:3]
