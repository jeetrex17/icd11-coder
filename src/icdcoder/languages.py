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


# Apply the same spelling rules to terms and input, preserving the original
# note if recognition fails. Do not discard vowel signs in Indic scripts.
_ARABIC_MARKS = re.compile(r"[\u0640\u064b-\u065f\u0670]")
_DIGITS = re.compile(r"\d")


def _normalise(value: str) -> str:
    value = _ARABIC_MARKS.sub("", unicodedata.normalize("NFC", value))
    # Bengali visarga is also used as a field separator after a heading.
    value = re.sub(r"ঃ(?=\s)", ":", value)
    return _DIGITS.sub(lambda m: str(unicodedata.decimal(m[0])), value)


def _aliases(table: list[str]) -> dict[str, str]:
    pairs = {}
    for row in table:
        english, *forms = row.split("|")
        for form in forms:
            key = _normalise(form).casefold()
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
_TARGETS = frozenset(_CONDITIONS.values())
_GLOSSARY = {**_CONDITIONS, **_aliases(_TABLES["features"])}
_LOOKUP = _pattern(_GLOSSARY)
_UNCOMPLICATED = _pattern(k for k, v in _GLOSSARY.items() if v == "uncomplicated")
_SKIP = _pattern("|".join(_TABLES["block"]).split("|"))
_FOREIGN = _aliases(_TABLES["headers"])
_NAMES = {
    **_FOREIGN,
    **{k.casefold(): k for k in ("Dx", "PMH", "FHx", "Plan", "Assessment")},
}
_SECTION = re.compile(
    r"(" + _pattern(_NAMES).pattern + r")\s*(?:[:：]|[–—]|-\s+)", re.I
)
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
    r"诊断明确为|门诊诊断为|出院诊断为|临床诊断为|主要诊断为|"
    r"le diagnostic retenu est|le diagnostic est|le diagnostic du jour est|diagnóstico de|utambuzi ni)"
    r"\s*(?:(?:une?|la|el|uma?)\s+)?(.+)"
    r"|(.+?)\s+(?:confirmad[oa]|confirmée?|подтвержден[ао]?|की पुष्टि हुई|"
    r"की पुष्टि हुई है|का निदान हुआ|की पुष्टि की गई|ની પુષ્ટિ થઈ|ধরা পড়েছে|"
    r"নিশ্চিত হয়েছে|imethibitishwa))",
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
    # In "sin complicaciones" only the complication is negated. Mask this
    # full modifier for the negation check, retaining it in the translation.
    if _SKIP.search(_UNCOMPLICATED.sub(" ", body)) or not _CONNECTORS.fullmatch(
        _LOOKUP.sub(" ", body)
    ):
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
    r"दर्ज किया गया|दर्ज हुआ है|पाया गया|पाई गई|मिला|मिली|निकला|निकली|देखा गया|दिखा|है|"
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
    r"antecedente|herman[oa]s?|abuela|abuelo|irmã|irmão|frère|sœur|брат|сестра|матери|отца|"
    r"prior|previous|past|excluded|probable|if|or|pending|possible)\b|"
    r"如果|若|儿子|女儿|兄|弟|姐|妹|既往|曾|无|未|不|排除|疑|否认|母|父|家族|考虑|"
    r"इतिहास|परिवार|मां|पूर्व|यदि|अगर|बहन|भाई|बेटी|बेटा|बेटे|नहीं|माता|पिता|माँ|पहले|संदेह|संभाव|નથી|માતા|પિતા|શંકા|નહીં|"
    r"ભાઈ|બહેન|દીકર|પુત્ર|અગાઉ|যদি|বাবা|মা |মায়ের|বোন|ভাই|নেই|নয়|সন্দেহ",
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
    if right.startswith("दर्ज") and not re.search(
        r"(?:जाँच|जांच|परीक्षण|क्लिनिक|परामर्श) में$", left
    ):
        return None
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


# These patterns must account for the whole clause. In particular, do not
# treat any mention near a diagnosis word as a statement about the patient.
_ASSERTIONS = (
    re.compile(r"(?:जाँच|जांच|परीक्षण) के बाद (.+?) का निदान (?:किया|हुआ|किया गया)"),
    re.compile(r"(?:आज का |अंतिम |मुख्य )?निदान\s+(.+?)\s+है"),
    re.compile(r"(?:દર્દીને\s+)?(.+?)(?:નું|\s+હોવાનું) નિદાન (?:કર્યું|થયું|કરવામાં આવ્યું)(?: છે)?"),
    re.compile(
        r"(?:تم تشخيص (?:المريض|المريضة) ب|أكد الفحص(?: السريري| المجهري)? تشخيص )(.+)"
    ),
    re.compile(
        r"(?:je retiens|je confirme|confermo|confirmo|trata-se de|control por|revue pour|"
        r"visite de contrôle pour|diagnóstico de hoy,|diagnóstico final,)\s+"
        r"(?:(?:une?|la|le|il|son|sa|el|uma?)\s+)?(.+)",
        re.I,
    ),
    re.compile(
        r"(?:die Untersuchung|das Labor|die \w+ambulanz) bestätigt (?:ein[e]? )?(.+)",
        re.I,
    ),
    re.compile(
        r"(?:heute |in der Sprechstunde )?wurde (?:eine? )?(.+?) (?:festgestellt|bestätigt)",
        re.I,
    ),
    re.compile(r"(?:диагностирован[ао]?|у пациента выявлен[ао]?)\s+(.+)", re.I),
    re.compile(
        r"(?:diagnóstico (?:de hoje|na consulta de hoje) é|mi impresión es)\s+(.+)",
        re.I,
    ),
)
_CONTRAST = re.compile(
    r"(?:suspeita de|sospecha de|suspicion de) (.+?),\s*"
    r"(?:mas o exame confirmou|pero el examen confirmó|mais l['’]examen confirme) (.+)",
    re.I,
)
_ARABIC_FIELD = re.compile(
    r"(?:و?الانطباع|التشخيص)(?: النهائي| السريري)?(?: هو)?(?:\s*[:：]\s*|\s+)"
    r"(.+?)(?:[،,]?\s+(?:دون تحديد (?:السبب|المسبب)|مجهول[ة]? السبب))?"
)
_ARABIC_VISIT = re.compile(
    r"(?:(?:ملاحظة تمريضية|فحص سريري|زيارة اليوم)\s*:\s*)?"
    r"(?:مريض[ة]?(?: \d+ سنة)? حضر(?:ت)?(?: .*)?|"
    r"لا يوجد سبب (?:واضح|معروف)(?: حتى الآن)?)"
)
_ARABIC_OTHER = re.compile(
    r"عائل|والد|تاريخ|سابق|محتمل|مستبعد|غير مؤكد|اشتباه|احتمال|"
    r"\b(?:أم|أب|ابن|ابنة|أخ|أخت|الأخت|الأخ|زوج|طفل)\w*"
)


def _assertion(clause: str) -> str | None:
    for pattern in _ASSERTIONS:
        match = pattern.fullmatch(clause)
        if match:
            return match[1]
    # Require a complete suspected diagnosis before the contrast and
    # a separate explicit confirmation. Keep all other conflicts unresolved.
    contrast = _CONTRAST.fullmatch(clause)
    if contrast and _translation(contrast[1]):
        return contrast[2]
    match = _ARABIC_FIELD.fullmatch(clause)
    return match[1] if match else None


def _visit_prefix(clause: str) -> str:
    """Keep an Arabic visit introduction separate from a following impression."""
    prefix, comma, rest = clause.partition("،")
    context = _normalise(prefix.strip())
    if (
        comma
        and _ARABIC_VISIT.fullmatch(context)
        and not _ARABIC_OTHER.search(context)
        and not _LOOKUP.search(context)
        and _ARABIC_FIELD.fullmatch(rest.strip())
    ):
        return prefix + comma
    return ""


def _diagnosis(clause: str) -> str | None:
    clause = clause.strip()
    asserted = _assertion(clause)
    if asserted is not None:
        return asserted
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
    last = _normalise(prefix.rstrip().rsplit("\n", 1)[-1].strip())
    heading = last.rstrip(":：–—-").strip().casefold()
    return bool(
        _BACKGROUND.fullmatch(last)
        or _NAMES.get(heading) in {"PMH", "FHx", "Plan"}
        or heading
        in {
            "mutter",
            "vater",
            "familienanamnese",
            "anamnese",
            "verdacht",
            "الأخ",
            "الأخت",
            "الوالد",
            "الوالدة",
            "الأم",
            "الأب",
            "मां",
            "बहन",
            "भाई",
            "माता",
            "માતા",
            "પિતા",
            "બહેન",
            "ભાઈ",
            "মায়ের",
            "বাবা",
            "মা",
            "বোন",
            "ভাই",
            "সন্দেহজনক",
            "تاريخ عائلي",
            "تاريخ مرضي",
            "इतिहास",
            "परिवार",
            "সন্দেহ",
            "محتمل",
            "ربما",
            "احتمال",
            "संभावित",
            "શંકા",
        }
    )


# Only a complete adjacent statement can refine an already explicit diagnosis.
# A later mention of the same qualifier can reverse or question the finding.
_DETAILS = {
    "migraine": (
        re.compile(r"aura|先兆|ऑरा", re.I),
        r"sin aura|sans aura|sem aura|无先兆|ऑरा नहीं है",
        r"con aura|avec aura|com aura|有先兆|ऑरा है",
        "aura",
    ),
    "dengue": (
        re.compile(r"alarma|alarme|alerte|警示|चेतावनी", re.I),
        r"sin signos de alarma|sem sinais de alarme|sans signes d'alerte|无警示征象|"
        r"चेतावनी के (?:कोई (?:भी )?)?लक्षण नहीं हैं",
        r"con signos de alarma|com sinais de alarme|avec signes d'alerte|伴警示征象|"
        r"चेतावनी के लक्षण हैं",
        "warning signs",
    ),
}


def _qualify(target: str, rest: str) -> str:
    if target not in _DETAILS:
        return target
    cue, negative, positive, feature = _DETAILS[target]
    match = _CLAUSE.search(rest)
    if (
        not match
        or rest[match.end() :].startswith(("?", "？", "؟"))
        or cue.search(rest[match.end() :])
    ):
        return target
    detail = match[0].strip()
    if re.fullmatch(negative, detail, re.I):
        return f"{target} without {feature}"
    if re.fullmatch(positive, detail, re.I):
        return f"{target} with {feature}"
    return target


def expand_diagnosis(text: str) -> str:
    """Expand a single fully recognised diagnosis. Preserve other sections."""
    note = text
    result = None
    for match in _CLAUSE.finditer(note):
        if len(match[0]) > 512:
            continue
        prefix = _visit_prefix(match[0]) if "،" in match[0] else ""
        clause = _normalise(match[0][len(prefix) :])
        body = _diagnosis(clause)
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
            # Some languages share a spelling with English (e.g. migraine).
            # Require a full positive assertion before promoting a cognate.
            if body.casefold() not in _TARGETS or _assertion(clause.strip()) != body:
                return text
            translated = body.casefold()
        rest = note[match.end() :]
        translated = _qualify(translated, rest)
        result = note[: match.start()] + prefix + "\nDx: " + translated + "\n" + rest
    return result or text
