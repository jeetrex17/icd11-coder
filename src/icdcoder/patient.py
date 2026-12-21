"""Who the patient is, read from the note, and what that rules out.

"28M boda rider ... fever" cannot be Congenital falciparum malaria (KA64.20),
however well "falciparum malaria" matches.  Age, sex and pregnancy are the
cheapest hard constraints on ICD-11 coding there are, so ``fit`` multiplies a
code's score by how well its titles suit the patient.

``read_patient`` errs towards "unknown": a wrong age or sex would rule the
right code out, so durations ("x2yrs", "6 months ago") are never ages.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_NUMS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    "sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
)
_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_MONTHS = ("mo", "mos", "month", "months")
_YOUNG = ("d", "day", "days", "w", "wk", "wks", "week", "weeks")

# Not the start of a number that is a dose, date or duration.
_NOT_AGE = r"(?<![\d.x<>@~])"
_SEX = r"(?P<sex>gentleman|female|woman|lady|male|boy|girl|man|m|f)(?![A-Za-z])"

# "28M", "9yo boy", "18mo girl", "62-year-old female", "4 yr old male"
_AGE_SEX = re.compile(
    _NOT_AGE + r"(?P<age>\d{1,2})(?:\.(?P<dec>\d))?\s*[-/]?\s*"
    r"(?P<unit>years?|yrs?|yo|months?|mos?|weeks?|wks?|days?|d)?(?:\s*-?\s*old\b)?\s*[-/]?\s*" + _SEX,
    re.IGNORECASE,
)
_AGE_OLD = re.compile(
    _NOT_AGE + r"(?P<age>\d{1,2})\s*-?\s*(?P<unit>years?|yrs?|yo|months?|mos?)\s*-?\s*old\b", re.IGNORECASE
)
# "55 years" on its own is only an age near the top of the note, never after "for".
_AGE_HEAD = re.compile(_NOT_AGE + r"(?<!for )(?P<age>\d{1,2})\s*(?P<unit>years?|yrs?|yo)\b(?!\s*old)", re.IGNORECASE)
_AGED = re.compile(r"\b(?:aged|age)\s+(?:is|of)?\s*:?\s*(?P<age>\d{1,2})\b", re.IGNORECASE)
_OF_AGE = re.compile(r"\b(?:gentleman|lady|man|woman|male|female)\s+(?:aged|of)\s+(?P<age>\d{1,2})\b", re.IGNORECASE)
_AGE_WORDS = re.compile(
    r"\b(?:he|she|the (?:boy|girl|baby|child|patient|client)|baby|patient)\s+(?:is|was|turns)\s+(?P<n1>" + _NUMS + r")\b(?P<m1>\s+months?)?(?!\s*(?:weeks?|days?|times|puffs|kilos|kg|hours?))"
    r"|\b(?:I'm|I am)\s+(?P<n2>" + _NUMS + r")(?P<m2>\s+months?)?\s+(?:now\b|years? old\b)"
    r"|\b(?:age|aged)\s+(?:is|of)?\s*(?P<n3>" + _NUMS + r")\b"
    r"|\b(?P<n4>" + _NUMS + r")[-\s]*(?:years?|yrs?)[-\s]+old\b",
    re.IGNORECASE | re.ASCII,  # English number words must be valid _NUM keys.
)
_PREG_YES = re.compile(
    r"\bpr[ée]gnant|pregnancy|\bANC\b|antenatal|\bG\s?\d\s?P\s?\d\b|gravid|\b\d{1,2}\s*/\s*40\b|gestation",
    re.IGNORECASE,
)
_PREG_NO = re.compile(r"(?:UPT|pregnancy test|hCG).{0,25}\b(?:neg|negative|not pregnant)|not pregnant", re.IGNORECASE)
_MALE_CTX = re.compile(
    r"\bBPH\b|prostat|circumci|penile|penis|testes|testicular|scrotum|balanitis|balanoposthitis", re.IGNORECASE
)
_FEMALE_CTX = re.compile(
    r"vagin|vulv|cervical (?:os|smear)|cervicitis|uter|\bovar|endometri|dysmenorrh|menstrua|dyspareun|"
    r"\bPID\b|\bIUD\b|\bCOC\b|\bPap\b|(?:last|my|her) period|\bperiods\b",
    re.IGNORECASE,
)


# A reading may end its sentence ("BP 156/98."); only a following digit rules a pair out.
_BP = re.compile(r"(?<![\d.])(?P<sys>\d{2,3})\s*/\s*(?P<dia>\d{2,3})(?!\d)")

DIABETES_CONTEXT = re.compile(
    r"diabet|\bT[12]DM\b|\bDM[12]?\b|\bNIDDM\b|\bIDDM\b|metformin|glibenclamide|glibenclamid|glimepiride|"
    r"gliclazide|glipizide|tolbutamide|sulphonylurea|sulfonylurea|insulin|sitagliptin|empagliflozin|"
    r"dapagliflozin|\bHbA1c\b|pioglitazone",
    re.IGNORECASE,
)


def blood_pressure(text: str) -> list[tuple[int, int]]:
    """Systolic/diastolic readings: "BP 162/104", "118/76".  Doses such as
    "80/480" do not look like pressures and are left out."""
    out = []
    for m in _BP.finditer(text):
        s, d = int(m.group("sys")), int(m.group("dia"))
        if 60 <= s <= 300 and 30 <= d <= 200 and s > d:
            out.append((s, d))
    return out


@dataclass(frozen=True)
class Patient:
    age_years: float | None = None
    sex: str | None = None  # "M" or "F"
    pregnant: bool | None = None  # None: the note says nothing either way

    @property
    def adult(self) -> bool | None:
        return None if self.age_years is None else self.age_years >= 18

    def describe(self) -> str:
        bits = []
        if self.age_years is not None:
            bits.append(f"age {self.age_years:g}")
        if self.sex:
            bits.append("male" if self.sex == "M" else "female")
        if self.pregnant is not None:
            bits.append("pregnant" if self.pregnant else "not pregnant")
        return ", ".join(bits)


def _years(n: float, unit: str | None) -> float:
    unit = (unit or "").lower()
    if unit in _MONTHS:
        return n / 12
    if unit in _YOUNG:
        return 0.0
    return n


def read_patient(text: str) -> Patient:
    """Age, sex and pregnancy status from the usual shorthand ("28M", "18mo girl", "@ 24/40")."""
    age: float | None = None
    sex: str | None = None

    m = _AGE_SEX.search(text)
    if m:
        age = _years(float(m.group("age")), m.group("unit")) + (float("0." + m.group("dec")) if m.group("dec") else 0.0)
        s = m.group("sex").lower()
        sex = "M" if s in ("m", "male", "boy", "man", "gentleman") else "F"
    else:
        m = _AGE_OLD.search(text) or _AGE_WORDS.search(text) or _AGED.search(text) or _OF_AGE.search(text) or _AGE_HEAD.search(text[:120])
        if m:
            g = m.groupdict()
            n = next((g[k] for k in ("n1", "n2", "n3", "n4") if g.get(k)), None)
            if n:
                age = _years(float(_NUM[n.lower()]), "months" if (g.get("m1") or g.get("m2")) else None)
            else:
                age = _years(float(g["age"]), g.get("unit"))

    if sex is None:
        him, her = re.search(r"\b(?:he|his|him)\b", text, re.I), re.search(r"\b(?:she|her)\b", text, re.I)
        # plain words count when only one gender is named anywhere ("a six-year-old boy");
        # "mother" and "father" are whoever brought the patient, not the patient
        women = re.findall(r"\b(?:female|women|woman|lady|girls?)\b", text, re.I)
        men = re.findall(r"(?<!fe)\b(?:male|men|man|gentleman|boys?)\b", text, re.I)
        if him and not her:
            sex = "M"
        elif her and not him:
            sex = "F"
        elif women and not men:
            sex = "F"
        elif men and not women:
            sex = "M"
        elif _MALE_CTX.search(text):
            sex = "M"
        elif _FEMALE_CTX.search(text):
            sex = "F"
    if sex == "M" or (age is not None and age < 10):
        return Patient(age, sex, False)

    no = _PREG_NO.search(text)
    yes = _PREG_YES.search(text)
    if yes and no:
        pregnant = bool(_PREG_YES.search(text[no.end():]))  # tested negative, then a later statement
    else:
        pregnant = (not no) if (yes or no) else None
    return Patient(age, sex, pregnant)


# -- what the patient's code titles may say --------------------------------------------

INFANT = re.compile(
    r"congenital|f[œe]tus|f[œe]tal|newborn|neonat|infant|\bchild\b|children|childhood|"
    r"adolescen|in the young|of infancy|birthweight|\bborn\b|stillbirth|\bbirth\b|neonate",
    re.IGNORECASE,
)
ADULT = re.compile(r"in adults?|\badults?\b|menopaus|prostat|elderly|\baged\b", re.IGNORECASE)
OBSTETRIC = re.compile(
    r"pregnan|obstetric|maternal|puerper|childbirth|\blabour\b|delivery|placenta|gravid|"
    r"antenatal|caesarean|fertilis|in vitro|eclampsia|trimester|antepartum|postpartum|"
    r"gestation|abortion|miscarriage|amniotic|\bPNC\b|\bANC\b",
    re.IGNORECASE,
)
FEMALE = re.compile(
    r"vagin|vulv|uter|\bovar|cervix|cervicitis|endometri|menstru|dysmenorrh|clitor|labia|"
    r"female|women|\bwoman\b|menopaus|oestrogen|estrogen|\bmother\b|"
    r"abort|eclampsia|pregnan|trimester|antepartum|postpartum|gravid",
    re.IGNORECASE,
)
MALE = re.compile(
    r"prostat|penis|penile|balanoposth|balanitis|scrot|testes|testicular|testis|epididym|\bmale\b|"
    r"\bmen\b|\bman\b|paternal|erection|ejacul|semen",
    re.IGNORECASE,
)
OFF = 0.02  # effectively out


def fit(titles: str, patient: Patient) -> float:
    """Multiplier for a code whose path titles are ``titles``."""
    m = 1.0
    adult = patient.adult
    if adult and INFANT.search(titles):
        m *= OFF
    if adult is False and ADULT.search(titles):
        m *= OFF
    if patient.sex == "M" and FEMALE.search(titles):
        m *= OFF
    if patient.sex == "F" and MALE.search(titles):
        m *= OFF
    if patient.pregnant and OBSTETRIC.search(titles):
        m *= 2.0
    if patient.pregnant is False and OBSTETRIC.search(titles):
        m *= OFF
    return m
