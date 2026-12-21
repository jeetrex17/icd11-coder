"""Conservative phrase matching for the English lexical index.

An AI-assisted glossary for explicit diagnosis fields and confirmations.
Unknown modifiers or conflicting statements leave the original text intact.
Never infer a diagnosis from symptoms or assume an unstated subtype.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

# Each line maps equivalent terms to an English query phrase. The spelling
# normaliser folds Latin accents but keeps combining marks in Indic scripts.
# \w excludes combining marks such as vowel signs in Devanagari.
_BOUND = r"[\w\u0900-\u097f\u0980-\u09ff\u0a80-\u0aff\u064b-\u065f]"
_HAN = re.compile(r"[\u4e00-\u9fff]")


def _aliases(table: list[str]) -> dict[str, str]:
    pairs = {}
    for row in table:
        english, *forms = row.split("|")
        for form in forms:
            key = unicodedata.normalize("NFC", form).casefold()
            pairs[key] = english
            if re.fullmatch("[a-zà-ÿ ]+", key):
                ascii_key = (
                    unicodedata.normalize("NFD", key).encode("ascii", "ignore").decode()
                )
                if (
                    len(ascii_key) > 2
                    and ascii_key != english
                    and ascii_key
                    not in {
                        "tete",
                        "pe",
                        "colon",
                        "cancer",
                    }
                ):
                    pairs[ascii_key] = english
    return pairs


def _pattern(forms) -> re.Pattern:
    terms = sorted(forms, key=lambda t: (-len(t), t))
    words = "|".join(re.escape(t) for t in terms if not _HAN.search(t))
    han = "|".join(re.escape(t) for t in terms if _HAN.search(t))
    return re.compile(rf"(?<!{_BOUND})(?:{words})(?!{_BOUND})|{han}", re.I)


with (Path(__file__).resolve().parents[2] / "data/phrases.json").open(
    encoding="utf8"
) as stream:
    _TABLES = json.load(stream)
_CONDITIONS = _aliases(_TABLES["conditions"])
_GLOSSARY = {**_CONDITIONS, **_aliases(_TABLES["features"])}
_LOOKUP = _pattern(_GLOSSARY)
_SKIP = _pattern("|".join(_TABLES["block"]).split("|"))
_FOREIGN = _aliases(_TABLES["headers"])
_NAMES = {
    **_FOREIGN,
    **{k.casefold(): k for k in ("Dx", "PMH", "FHx", "Plan", "Assessment")},
}
_SECTION = re.compile(r"(" + _pattern(_NAMES).pattern + r")\s*[:：]", re.I)
_AMBIGUOUS = frozenset("ASMA TOS DOR FIGO HOMA".split())


def _replace(match: re.Match) -> str:
    source = match[0]
    if source in _AMBIGUOUS:
        return source
    target = _GLOSSARY.get(source.casefold(), source)
    return f" {target} " if _HAN.search(source) else target


# Treat unfamiliar modifiers as a reason to skip the whole field. Partial
# translations could erase a negation, uncertainty or change of subject.
_CONNECTORS = re.compile(r"(?:[\s,،，]|\b(?:con|avec|com|with)\b)*", re.I)


_CLAUSE = re.compile(r"[^.;!?\n。！？；।؟؛]+")
_CONFIRM = re.compile(
    r"(?:(?:se confirma|se confirmó|on confirme|examen confirme|foi confirmad[oa]|"
    r"يؤكد الفحص|确诊为|诊断为|最终诊断为|新诊断为|确诊|诊断是|"
    r"le diagnostic est|le diagnostic du jour est|diagnóstico de|utambuzi ni)"
    r"\s*(?:(?:une?|la|el|uma?)\s+)?(.+)"
    r"|(.+?)\s+(?:confirmad[oa]|confirmée?|подтвержден[ао]?|की पुष्टि हुई|"
    r"की पुष्टि हुई है|ની પુષ્ટિ થઈ|imethibitishwa))",
    re.I,
)
# A known heading inside another person's history can look like a new
# assessment. Only accept neutral or explicit clinician prefixes.
_PREFIX = re.compile(
    r"(?:(?:médico|médecin|doctor|clinician|daktari|医生|डॉक्टर|ડૉક્ટર|врач)"
    r"\s*[:：]\s*)?",
    re.I,
)


def _translation(body: str) -> str:
    body = body.strip()
    if not body or any(m[0] in _AMBIGUOUS for m in _LOOKUP.finditer(body)):
        return ""
    # A complete phrase can contain its own negation, e.g. migraine
    # without aura. Never strip the modifier to make a partial match.
    exact = _CONDITIONS.get(body.casefold())
    if exact:
        return exact
    if _SKIP.search(body) or not _CONNECTORS.fullmatch(_LOOKUP.sub(" ", body)):
        return ""
    if sum(m[0].casefold() in _CONDITIONS for m in _LOOKUP.finditer(body)) != 1:
        return ""
    return " ".join(_LOOKUP.sub(_replace, body).split())


# Accept documented findings in prose. Require the complete condition at
# the edge of a confirmation, to avoid dropping unfamiliar subtype words.
_FINDING = re.compile(
    r"(?:confirma(?:ron|do|da)?|confirmó|confirmou|confirme|a confirmé|"
    r"muestra|mostra|mostrou|montre|a montré|revela|révèle|diagnostica|"
    r"diagnosticó|diagnostiqué|diagnosticado|diagnosticada|constató|"
    r"показал[ао]?|подтвердил[ао]?|установлен[ао]?|выявлен[ао]?|"
    r"تم تأكيد|تم تشخيص|أكد الفحص|أظهر الفحص|أظهر|"
    r"确认|证实|确诊为|确诊|诊断为|显示|提示为|"
    r"imethibitisha|imeonyesha|umethibitisha|zimethibitisha|"
    r"में|માં|পরীক্ষায়|পরীক্ষায়)"
    r"(?:\s+(?:une?|des|la|le|el|uma?|de|du|una|un diagnóstico de))?$",
    re.I,
)
_FINDING_END = re.compile(
    r"(?:की पुष्टि (?:हुई|हो गई|हुई है|की गई)|का निदान (?:हुआ|हुआ है|किया गया)|"
    r"पाया गया|पाई गई|मिला|मिली|निकला|निकली|देखा गया|दिखा|है|"
    r"જણાય[ાોુ]ં?|મળ્ય[ાોુ]ં?|ની પુષ્ટિ થઈ|નું નિદાન થયું|છે|"
    r"ধরা পড়েছে|ধরা পড়ল|নিশ্চিত হয়েছে|নিশ্চিত|"
    r"confirmad[oa]|confirmée?|подтвержден[ао]?|imethibitishwa|"
    r"confirmed|diagnosed|is confirmed|wurde bestätigt)",
    re.I,
)
_UNSAFE = re.compile(
    r"[:：?¿]|^(?:se |caso )|\b(?:si|caso|cuando|quand|lorsque|если|لو|إذا|non|ne|pas|aucune?|ni|sin|não|nao|sem|nie|nicht|nein|"
    r"negar|nega|antécédent|hermana|hermano|hijo|hija|filho|filha|fils|fille|"
    r"familia|famille|familial|familiar|père|mère|enfant de|sospetta|"
    r"не|ранее|отрицательно|لم|ليس|دون|والد|والدة|الأب|الأم|"
    r"prior|previous|past|excluded|probable|if|or|pending|possible)\b|"
    r"如果|若|儿子|女儿|兄|弟|姐|妹|既往|曾|无|未|不|排除|疑|否认|母|父|家族|考虑|"
    r"यदि|अगर|बहन|भाई|बेटी|बेटा|बेटे|नहीं|माता|पिता|माँ|पहले|संदेह|संभाव|નથી|માતા|પિતા|શંકા|નહીં|"
    r"ભાઈ|બહેન|દીકર|પુત્ર|যদি|বাবা|মা |নেই|নয়|সন্দেহ",
    re.I,
)


def _narrative(clause: str) -> str | None:
    if (
        (
            clause.isascii()
            and not re.search(
                r"confirm|muestra|mostr|montr|revel|diagnostic|imeonyesha|imethibitisha",
                clause,
                re.I,
            )
        )
        or _UNSAFE.search(clause)
        or _SKIP.search(clause)
    ):
        return None
    hits = [m for m in _LOOKUP.finditer(clause) if m[0].casefold() in _CONDITIONS]
    if len(hits) != 1:
        return None
    match = hits[0]
    left, right = clause[: match.start()].strip(), clause[match.end() :].strip()
    if right and not _FINDING_END.fullmatch(right):
        return None
    cue = _FINDING.search(left)
    if cue and (
        not cue.start()
        or not left[cue.start() - 1].isalpha()
        or _HAN.search(cue[0])
        or cue[0] == "માં"
    ):
        if cue[0] in {"में", "માં"} and not right:
            return None
        return match[0]
    return None


def _diagnosis(clause: str) -> str | None:
    marker = _SECTION.search(clause)
    if marker:
        prefix = clause[: marker.start()].strip()
        if not _PREFIX.fullmatch(prefix):
            return None
        if _NAMES.get(marker[1].casefold()) not in ("Dx", "Assessment"):
            return None
        return clause[marker.end() :].strip()
    confirmed = _CONFIRM.fullmatch(clause.strip())
    if confirmed:
        candidate = (confirmed[1] or confirmed[2]).strip()
        if _translation(candidate):
            return candidate
    return _narrative(clause)


_BACKGROUND = re.compile(
    r"(?:fhx?|pmh|hx|plan|family history|history|possible|suspected|mother|father|madre|padre|mère|père|mãe|pai|माँ|पिता|母亲|父亲|الأم|الأب|мать|отец|"
    r"antecedentes(?: familiares)?|antécédents(?: familiaux)?|historia familiar|"
    r"historia ya familia|पारिवारिक इतिहास|家族史|التاريخ العائلي|семейный анамнез)\s*[:：]?",
    re.I,
)


def follows_background(prefix: str) -> bool:
    return bool(_BACKGROUND.fullmatch(prefix.rstrip().rsplit("\n", 1)[-1].strip()))


def expand_diagnosis(text: str) -> str:
    """Expand a single fully recognised diagnosis. Preserve other sections."""
    note = unicodedata.normalize("NFC", text)
    result = None
    for match in _CLAUSE.finditer(note):
        if len(match[0]) > 512:
            continue
        body = _diagnosis(match[0])
        if body is None:
            continue
        before = note[max(0, match.start() - 100) : match.start()]
        if before.endswith(("?", "？", "؟")) or follows_background(before):
            return text
        if result is not None or note[match.end() : match.end() + 1] in (
            "?",
            "？",
            "؟",
        ):
            return text
        translated = _translation(body)
        if not translated or translated == body:
            return text
        result = (
            note[: match.start()] + "\nDx: " + translated + "\n" + note[match.end() :]
        )
    return result or text
