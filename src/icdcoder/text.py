"""Turning note text into a weighted bag of terms.

Two things about consult notes make a plain bag of words a poor query:

* clinicians list what the patient does *not* have ("No cough. mRDT NEG.
  malaria excluded") and what they considered and dropped ("?malaria");
* the diagnosis lives in a few places (``Dx:``, ``Imp:``, "this is ...",
  "you have ...") while most of the note is history, exam and a drug plan.

``read_note`` reads a note clause by clause and gives each term a weight
that reflects that.  ``terms`` is the tokeniser shared by notes and by code
titles, so both sides see the same spelling.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9']*|\d+")

# Numbers spelled out in notes, as digits where titles have them:
# "type two diabetes" should meet "Type 2 diabetes mellitus".
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "first": "1st",
    "second": "2nd", "third": "3rd", "fourth": "4th",
}

# British (WHO) <-> American spellings and a few variants, applied to both
# notes and titles so neither side is penalised.
SPELLING = (
    ("haem", "hem"),
    ("oedem", "edem"),
    ("oesoph", "esoph"),
    ("paed", "ped"),
    ("anaem", "anem"),
    ("ischaem", "ischem"),
    ("diarrhoea", "diarrhea"),
    ("aetiolog", "etiolog"),
    ("tumour", "tumor"),
    ("behaviour", "behavior"),
    ("oestr", "estr"),
    ("foet", "fet"),
    ("orthopaed", "orthoped"),
    ("coeliac", "celiac"),
    ("dyspnoea", "dyspnea"),
    ("orthopnoea", "orthopnea"),
    ("leukaem", "leukem"),
    ("gynaec", "gynec"),
    ("anaesth", "anesth"),
)
_SPELL_RE = re.compile("|".join(a for a, _ in SPELLING))
_SPELL_MAP = dict(SPELLING)

# Function words and coding boilerplate.  Dropped from notes and titles
# alike: they carry no signal about which code is right.
STOPWORDS = frozenset(
    """
    a an and any are as at be been both but by due for from had has have he her
    his how i if in into is it its me my no nor not of on or our she so than
    that the their them then there these they this those to was we were what
    when where which who with without you your
    associated classifiable classified elsewhere following including
    involvement nec nos otherwise specified type types unspecified
    undetermined unknown
   """.split()
)

# Words that fill notes but say nothing about the diagnosis: doses, times,
# counts, shop talk.  Never used as query terms.
NOTE_DROP = frozenset(
    """
    mg mcg kg ml tab tabs tablet tablets dose od bd tds qid prn stat im iv po sc
    nocte mane puffs puff neb nebs inh inhaler spill
    day days week weeks month months year years yr yrs hour hours min mins
    minute minutes am pm
    one two three four five six seven eight nine ten eleven twelve thirteen
    twenty thirty forty fifty sixty seventy eighty ninety hundred thousand
    once twice first second third
    yes okay ok oh ah hmm um uh well just get got give given take taken keep
    brought bring came come goes going went make made let look see seen say
    said tell told ask asked want need know think thing things happened happen
    because although though while also even still already yet again ever lot
    lots bit some each every same own more most much many few little than then
    there here whom whose why
    pt dr clinician provider parents brother sister review visit attended
    follow referral referred refer returned plan impression hx c/o co hpi pmh
    meds medication therapy treat treated treating counsel counselled
    counseling advice advise advised education discussed discussed
    bp rr pr spo2 sat sats gcs crt rbs fbs a1c mch wbc tft tfts ua creat cxr
    xray x-ray ecg ekg pitc vdrl hbsag mps
    nil nil
   """.split()
)
# Common symptoms and body regions: real words, but in nearly every note, so
# they rank codes only weakly.
NOTE_LOW = frozenset(
    """
    fever febrile pyrexia pain pains painful ache aching swelling swollen
    tender tenderness cough headache vomiting vomit nausea diarrhoea
    constipation rash itch itchy itchy sore discharge fatigue tired tiredness
    weakness dizzy dizziness breathless breathlessness sob wheeze wheezing
    chest abdo abdominal abdomen throat nose neck blood bleeding urine urinary
    stool stools skin eye eyes ear ears face hand hands foot feet leg legs arm
    arms joint joints glands lymph mild moderate severe
   """.split()
)
LOW_W = 0.3
DIGIT_W = 0.3
CAP_W = 3.0

# "x3/7", "x2", "Q2" style frequency shorthand.
_SHORTHAND = re.compile(r"^[a-z]\d+$")
_PROTECTED = frozenset({"t1dm", "t2dm", "hba1c", "cd4", "b12", "spo2", "o2", "hb", "ft4", "ft3", "tsh", "il6", "igg4", "aptt", "inr"})


def normalize_token(tok: str) -> str:
    t = tok.lower().replace("'", "")
    t = _SPELL_RE.sub(lambda m: _SPELL_MAP[m.group(0)], t)
    # crude plural folding: "infections" -> "infection", but keep
    # "sinusitis", "gas", "pus" and friends
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    return _NUMBER_WORDS.get(t, t)


def fold_accents(text: str) -> str:
    """Keep a Latin word together when one writer omits its accents."""
    if text.isascii():
        return text
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def terms(text: str) -> list[str]:
    """Normalized tokens of ``text``: words and digits, minus stopwords."""
    out = []
    for m in TOKEN.finditer(fold_accents(text)):
        t = normalize_token(m.group(0))
        if (len(t) >= 2 or t.isdigit()) and t not in STOPWORDS:
            out.append(t)
    return out


def generic_weight(t: str) -> float:
    """How much a note term counts: 0 for filler, LOW_W for common symptoms, 1 otherwise."""
    if t in STOPWORDS or t in NOTE_DROP:
        return 0.0
    if t.isdigit():
        return DIGIT_W  # only ever useful next to a word ("stage 1", "type 2")
    if len(t) < 2 or (_SHORTHAND.match(t) and t not in _PROTECTED):
        return 0.0
    if t in NOTE_LOW:
        return LOW_W
    return 1.0


# -- note reading -------------------------------------------------------------------

# Header at the start of a line: "S:", "O/E:", "Ix:", "A:", "Imp:", "P:" ...
HEADER = re.compile(
    r"^\s*(?P<h>O\s*/\s*E|P\s*/\s*E|C\s*/\s*O|Problem\s+list|Assessment|Diagnosis|"
    r"Objective|Subjective|History|Treatment|Medication|Plan|Exam|Labs|Impression|"
    r"Imp|DDx|FHx?|SHx?|PMH|Hx|Ix|Mx|Dx|PE|S|O|A|P|C/O|CO)\s*[:.\-]",
    re.IGNORECASE,
)
# The same headers in the middle of a line: "... CXR: R lower zone opacity."
INLINE_HEADER = re.compile(
    r"(?<!^)(?<![\w/])(?P<h>(?i:Dx|DDx|Imp|Impression|Assessment|Diagnosis|Problem list|Plan|Exam|PMH|FHx?|SHx?)|Hx|Ix|Mx|C/O|CO|S|O|A|P)(?=\s*:)",
)
# Where in the note is the diagnosis?
SECTION_W = {
    "a": 3.0,
    "imp": 3.0,
    "impression": 3.0,
    "ddx": 2.0,
    "dx": 3.0,
    "assessment": 3.0,
    "diagnosis": 3.0,
    "problemlist": 3.0,
    "s": 1.2,
    "subjective": 1.2,
    "history": 1.0,
    "hx": 0.3,
    "pmh": 0.3,
    "sh": 0.1,
    "shx": 0.1,
    "fh": 0.1,
    "fhx": 0.1,
    "o": 0.7,
    "o/e": 0.7,
    "pe": 0.7,
    "exam": 0.7,
    "objective": 0.7,
    "ix": 1.0,
    "labs": 1.0,
    "p": 0.4,
    "plan": 0.4,
    "treatment": 0.4,
    "mx": 0.4,
    "medication": 0.2,
}
# Sections that never hold the diagnosis made today
BACKGROUND_SECTIONS = frozenset({"hx", "pmh", "sh", "shx", "fh", "fhx", "p", "plan", "treatment", "mx", "medication"})
DOCTOR_W, PATIENT_W = 1.3, 0.7
DOCTOR = re.compile(r"^\s*(?:Doctor|Clinician|Nurse|Provider|Physician|Dr|PA|NP)\s*:", re.IGNORECASE)
PATIENT = re.compile(
    r"^\s*(?:Patient|Mother|Father|Mum|Mama|Parent|Guardian|Relative|Caregiver|Client|Son|Daughter)\s*:",
    re.IGNORECASE,
)

# Diagnosis in words, inside a clause: "This is an asthma attack, moderate."
DX_CUES = (
    "this is",
    "looks like",
    "this sounds like",
    "assessment is",
    "in keeping with",
    "fits with",
    "most consistent",
    "my conclusion",
    "you have",
    "what you have is",
    "we call",
    "consistent with",
    "impression",
    "diagnosed",
    "probably",
    "suggestive of",
    "confirms",
    "confirmed",
    "represent",
    "classical",
    "typical of",
)
DX_BOOST = 2.5
# Considered and dropped, or not yet confirmed: "?UTI", "thought it was malaria".
HYP_CUES = (
    "thought it was",
    "initially",
    "was treated as",
    "treated for",
    "suspected",
    "query",
    "versus",
    " vs ",
    "differential",
    "rule out",
    "r/o",
    "possible",
    "to exclude",
    "consider",
    "i think",
    "maybe",
    "wondering",
)
# Stable background, not the reason for the visit: "known hypertensive on ...".
HX_CUES = (
    "history of",
    "hx of",
    "previously",
    "past medical",
    "stable on",
    "continue",
    "refill",
    "family history",
    "fhx",
    "longstanding",
    "controlled on",
    "well controlled",
    "well-controlled",
    "background",
    "comorbid",
    "co-existing",
    "coexisting",
    "remains on",
    "remain on",
    "still on",
    "on treatment for",
    "under treatment",
)
# A comorbidity the clinician marks as under control is background:
# "HTN controlled", "asthma stable" (the clause ends that way), and the
# other way round, "Stable HTN on amlodipine", "well controlled diabetes".
# "stable angina" is a diagnosis, as are stable vitals or a stable patient,
# so the word in front of those does not count.
STABLE = re.compile(r"\b(?:controlled|stable|unchanged)\b\W*$", re.IGNORECASE)
STABLE_BEFORE = re.compile(
    r"\b(?:stable|controlled|well[- ]controlled|unchanged)\s+(?!angina|vitals?|vital|signs|patient|condition|fracture|spine|sats|ha?emodynamic)\w",
    re.IGNORECASE,
)

# Advice and safety-netting: "return if ...", "refer ...", "screen".
PLAN_CUES = (
    "return if",
    "come back",
    "will refer",
    "refer to",
    "referral to",
    "refer for",
    "refer him",
    "refer her",
    "screen",
    "vaccin",
    "immuni",
    "prophyla",
    "counsel",
    "advised",
    "educat",
    "tracing",
    "risk of",
    "warned",
    "watch",
    "avoid",
    "return immediately",
    "if ",
    "if it",
)

# Negation.  Forward cues open a scope ("no cough or fever"); POST_NEG words
# close one on the terms before them ("malaria excluded", "UPT neg").
NEG_CUES = frozenset(
    """no not non denies denied deny without absent nil none nothing neither nor
    never unremarkable""".split()
)
POST_NEG = frozenset("negative neg excluded absent nil unremarkable undetected misdiagnosis misdiagnosed".split())
# A scope stops at a contrast or at a verb that starts a new statement.
SCOPE_END = frozenset(
    """but however although except otherwise instead yet positive developed
    presents complains started began has have had is are was were still
    present shows found reveals noted notes reports c/o""".split()
)
NEG_SCOPE = 8
SENT_SPLIT = re.compile(r"[.;!?]+")
CLAUSE_SPLIT = re.compile(r"[,:]")


@dataclass
class NoteTerms:
    """What the note says, in retrieval terms."""

    query: dict[str, float]  # term -> weight
    spans: list[list[tuple[str, float]]] = field(default_factory=list)  # per clause, in order, affirmed tokens only
    # the same weights without the NOTE_LOW discount: "leg" ranks codes
    # weakly (every note has body words) but is exactly what tells "lower
    # limb DVT" from "DVT" when it sits next to the diagnosis
    plain: dict[str, float] = field(default_factory=dict)
    bg: list[bool] = field(default_factory=list)  # per span: history, a stable comorbidity, medication or plan, not a diagnosis made now
    sent: list[int] = field(default_factory=list)  # per span: which sentence it belongs to


def read_note(text: str) -> NoteTerms:
    """Weighted query terms for a note.

    A term counts for its strongest context, not for how often it recurs: a
    term in the assessment or a diagnosis sentence is worth several times one
    in the background history.  Negated terms are dropped, and terms in a
    considered-and-dropped clause ("?malaria") keep a low weight.
    """
    pos: dict[str, float] = {}
    count: dict[str, int] = defaultdict(int)
    neg: dict[str, float] = defaultdict(float)
    spans: list[list[tuple[str, float]]] = []
    bgs: list[bool] = []
    sents: list[int] = []
    section: list[str | None] = [None]

    for raw in fold_accents(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        # "... CXR: R lower zone opacity." -> its own line under the CXR header.
        if not (DOCTOR.match(line) or PATIENT.match(line)):
            line = INLINE_HEADER.sub(lambda m: "\n" + m.group("h"), line)
        for part in line.split("\n"):
            _line(part, section, pos, count, neg, spans, bgs, sents)

    out = {}
    for t, v in pos.items():
        # repeating a term adds a little, not linearly
        v = min(v * min(1 + 0.2 * (count[t] - 1), 1.6), CAP_W)
        n = neg.get(t, 0.0)
        if v > n:
            out[t] = v - 0.5 * n if n else v
    return NoteTerms(query=out, spans=spans, plain={t: v / LOW_W if t in NOTE_LOW else v for t, v in out.items()}, bg=bgs, sent=sents)


def note_query(text: str) -> dict[str, float]:
    return read_note(text).query


def _line(
    part: str,
    section: list[str | None],
    pos: dict[str, float],
    count: dict[str, int],
    neg: dict[str, float],
    spans: list[list[tuple[str, float]]],
    bgs: list[bool],
    sents: list[int],
) -> None:
    w = 1.0
    if d := DOCTOR.match(part):
        w *= DOCTOR_W
        body = part[d.end():]
        section[0] = None
    elif p := PATIENT.match(part):
        w *= PATIENT_W
        body = part[p.end():]
        section[0] = None
    elif h := HEADER.match(part):
        section[0] = re.sub(r"[\s/.]", "", h.group("h")).lower()
        body = part[h.end():]
    else:
        body = part
    if section[0]:
        w *= SECTION_W.get(section[0], 1.0)
    bg_section = section[0] in BACKGROUND_SECTIONS

    # Sentence by sentence, then clause by clause.  Advice cues apply to the
    # whole sentence ("If he drools, can't open his mouth or can't drink ...");
    # a negation scope can run past a comma ("No cough, fever or night sweats").
    start = 0
    sidx = len(sents)  # sentences are numbered across the note by their first clause
    for m in SENT_SPLIT.finditer(body):
        _sentence(body[start : m.start()], w, "?" in m.group(0), pos, count, neg, spans, bgs, bg_section, sents, sidx)
        sidx += 1
        start = m.end()
    _sentence(body[start:], w, False, pos, count, neg, spans, bgs, bg_section, sents, sidx)


# Reuse the existing exclusion scopes. "Ruled out X" works forward,
# "X was ruled out" works backward, and "not ruled out" remains uncertain.
_UNRESOLVED = re.compile(
    r"\b(?:not|cannot|never|can['’]t|couldn['’]t)(?:\s+(?:yet|been|be|fully)){0,3}\s+ruled\s+out\b", re.I
)
_FORWARD_EXCLUSION = re.compile(
    r"^\s*(?:(?:we|i|they|tests?|exam|imaging|ecg|ekg|mri|ct|cxr|ultrasound|x-ray|workup|testing|investigations?)\s+"
    r"(?:(?:have|has|had)\s+)?)?ruled\s+out\b", re.I
)
_BACKWARD_EXCLUSION = re.compile(r"\b(?:(?:was|were|is|are|has been|have been)\s+)?ruled\s+out\b", re.I)


# Only a trailing assessment of likelihood affects the preceding condition.
# "Unlikely to recur" describes prognosis, not absence of the diagnosis.
_UNLIKELY = re.compile(r"\bunlikely(?:\s+clinically)?\s*$", re.I)
_UNKNOWN_STATUS = re.compile(r"\s*\w+\s+status\s+(?:unknown|unspecified|undetermined)\s*", re.I)


def _exclusion_scope(clause: str) -> str:
    if _UNLIKELY.search(clause) and not re.search(r"\bnot\s+unlikely\b", clause, re.I):
        # Preserve an affirmative subject before a contrast.
        parts = re.split(r"\b(?:but|however|although|and|with)\b", clause, flags=re.I)
        return " ".join(parts[:-1])
    if "ruled" not in clause.lower():
        return clause
    uncertain = _UNRESOLVED.sub("possible", clause)
    forward = _FORWARD_EXCLUSION.sub("no", uncertain)
    return _BACKWARD_EXCLUSION.sub("excluded", forward)


def _sentence(
    sentence: str,
    w: float,
    question: bool,
    pos: dict[str, float],
    count: dict[str, int],
    neg: dict[str, float],
    spans: list[list[tuple[str, float]]],
    bgs: list[bool],
    bg_section: bool,
    sents: list[int],
    sidx: int,
) -> None:
    sent_low = sentence.lower()
    plan = any(cue in sent_low for cue in PLAN_CUES)
    open_scope = False
    prev_clause = ""
    # Keep the test subject beside its result, even in a lab-style key/value pair.
    sentence = re.sub(r"[:,]\s*(?=neg(?:ative)?\b)", " ", sentence, flags=re.I)
    for raw in CLAUSE_SPLIT.split(sentence):
        # An unknown modifier cannot establish a subtype of the prior diagnosis.
        if prev_clause.strip() and _UNKNOWN_STATUS.fullmatch(raw):
            continue
        clause = _exclusion_scope(raw)
        open_scope = _clause(clause, question, plan, w, pos, count, neg, spans, open_scope, prev_clause, bgs, bg_section, sents, sidx)
        prev_clause = clause


# Limit this to explicit ownership. "Mother: my child has ..." and
# "my mother says ..." can describe the patient and must remain usable.
RELATIVE = re.compile(
    r"^\s*(?:(?:my|his|her|their|patient['’]s)\s+(?:mother|father|sister|brother|aunt|uncle|grandmother|grandfather)"
    r"\s+(?:has|had|suffers from|was diagnosed with|died of|died from)|"
    r"family members (?:are |were )?(?:also )?affected|"
    r"(?:su|mi) (?:madre|padre|herman[oa]) (?:tiene|tenia|padece)|"
    r"(?:sa|son|ma|mon) (?:mere|pere|frere|soeur) (?:a|avait|souffre de)|"
    r"(?:sua|seu|minha|meu) (?:mae|pai|irmao|irma) (?:tem|tinha|sofre de))\b", re.I,
)
_SUBJECT_SWITCH = re.compile(
    r"\b(?:(?:but|and)\s+(?:I|the patient)|(?:pero|y) (?:yo|(?:el|la) paciente)|"
    r"(?:mais|et) (?:je|(?:le|la) patiente?)|(?:mas|e) (?:eu|(?:o|a) paciente))\b", re.I,
)

# Common Romance function words have rare, high-weight matches in English
# WHO names. Keep them only next to the differentiating word of that name.
_NAME_PARTICLES = {
    "de": {"quervain", "morgan", "attachment"},
    "la": {"crosse"},
    "le": {"fort"},
    "del": {"5", "castillo"},
    "para": {"central", "ovarian", "infectious"},
    "et": {"plantaris"},
    "el": set(),
    "al": {"amyloidosis"},
    "na": {"low"},
}


TEST_WORDS = frozenset("test is was result rdt pcr smear antigen rapid antibody pitc".split())


def _post_negated(toks: list[tuple[str, str]]) -> set[int]:
    """Keep an adjacent diagnosis in terse notes like 'asthma HIV test neg'."""
    denied = set()
    for i, (raw, _) in enumerate(toks):
        result = raw.lower()
        if result not in POST_NEG:
            continue
        start = max(0, i - 3)
        if result in {"negative", "neg"}:
            start = max(0, i - 1)
            while start and toks[start][1] in TEST_WORDS:
                start -= 1
        denied.update(range(start, i + 1))
    return denied


def _clause(
    clause: str,
    question: bool,
    plan: bool,
    w: float,
    pos: dict[str, float],
    count: dict[str, int],
    neg: dict[str, float],
    spans: list[list[tuple[str, float]]],
    carry_neg: bool,
    prev_clause: str,
    bgs: list[bool],
    bg_section: bool,
    sents: list[int],
    sidx: int,
) -> bool:
    """Score one clause.  Returns True if a negation scope is still open at its end."""
    if RELATIVE.match(clause):
        # Retain a change of subject even without punctuation.
        parts = _SUBJECT_SWITCH.split(clause, maxsplit=1)
        if len(parts) == 1:
            return False
        clause = parts[1]
    raws = TOKEN.findall(clause)
    toks = []
    for i, raw in enumerate(raws):
        t = normalize_token(raw)
        if t in _NAME_PARTICLES:
            following = raws[i + 1].lower() if i + 1 < len(raws) else ""
            low_sodium = t == "na" and i > 0 and raws[i - 1].lower() == "low"
            if following not in _NAME_PARTICLES[t] and not low_sodium:
                continue
        if len(t) < 2 and not t.isdigit():
            continue
        if t.isdigit():
            # a bare number is a dose, a vital sign or a date; keep it only
            # when it sits next to a word
            word = lambda j: 0 <= j < len(raws) and raws[j][:1].isalpha()  # noqa: E731
            if not (word(i - 1) or word(i + 1)):
                continue
        toks.append((raw, t))
    if not toks:
        return False

    # A clause that is only a negation word negates the one before it
    # ("HIV test (PITC): negative").
    if all(raw.lower() in POST_NEG for raw, _ in toks) and prev_clause:
        previous = set(terms(prev_clause))
        for t in previous:
            neg[t] += w
        if spans and sents[-1] == sidx:
            spans[-1] = [(t, weight) for t, weight in spans[-1] if t not in previous]
        return False

    cl = clause.lower()
    weight = w
    history = bool(re.search(r"\bknown\b", cl)) or any(cue in cl for cue in HX_CUES)
    dx = any(cue in cl for cue in DX_CUES) or bool(re.search(r"\blikely\b", cl))
    if dx:
        weight *= DX_BOOST
    elif question or cl.startswith("?") or any(cue in cl for cue in HYP_CUES):
        weight *= LOW_W
    elif history or STABLE.search(cl) or STABLE_BEFORE.search(cl):
        weight *= LOW_W
    if plan and not dx:
        weight *= LOW_W
    weight = min(weight, CAP_W)
    # history, a stable comorbidity or a plan sentence, unless it states a diagnosis
    is_bg = not dx and (bg_section or plan or history or bool(STABLE.search(cl) or STABLE_BEFORE.search(cl)))

    negating = carry_neg
    budget = NEG_SCOPE
    cur: list[tuple[str, float]] = []
    # A negative result suppresses the preceding words as phrase matches
    # too. Work by position so a later, positive mention survives.
    excluded = _post_negated(toks)
    for i, (raw, t) in enumerate(toks):
        low = raw.lower()
        if low in NEG_CUES:
            negating, budget = True, NEG_SCOPE
            continue
        if low in SCOPE_END:
            negating = False
        g = generic_weight(t)
        if not g or low in POST_NEG:
            continue
        if negating:
            neg[t] += weight
            budget -= 1
            if budget <= 0:
                negating = False
        else:
            eff = weight * g
            pos[t] = max(pos.get(t, 0.0), eff)
            count[t] += 1
            if i not in excluded:
                cur.append((t, eff))

    for i in excluded:
        raw, t = toks[i]
        if raw.lower() not in POST_NEG and generic_weight(t):
            neg[t] += weight

    if cur:
        spans.append(cur)
        bgs.append(is_bg)
        sents.append(sidx)
    return negating
