#!/usr/bin/env python3
"""Turn WHO's ICD-11 MMS 2026-01 release files into data the coder can ship.

    scripts/fetch_who.sh /tmp/who_dl                  # download + pdftotext
    python3 scripts/build_who_data.py /tmp/who_dl     # -> data/who_*.jsonl

Sources (both linked from the public browser at icd.who.int/browse/2026-01):

* SimpleTabulation-ICD-11-MMS-en.txt  -- the spine: chapters, blocks and the
  Parent link for every entity, so codes get their block titles as context.
* mms.txt (pdftotext of the print PDF) -- per code: definition, inclusion
  terms, and exclusion terms with the code each one is "coded elsewhere".

Inclusions and exclusions are what make clinical words reach official
titles: FB53.0 is "Adhesive capsulitis of shoulder" but its inclusion term
is "Frozen shoulder".  WHO publishes the print file under CC BY-ND 3.0 IGO;
the terms are copied verbatim and attributed in the README.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.mms import MMS, normalize  # noqa: E402

FOOTER = re.compile(r"^\s*(?:ICD-11 MMS\s+\d+|\d+\s+ICD-11 MMS)\s*$")
# A code at the start of a line: " 1A00             Cholera", "1A03.0   Enteropathogenic ..."
CODE_LINE = re.compile(r"^\s?([0-9A-Z]{4,5}(?:\.[0-9A-Z]{1,2})?)\s{2,}(\S.*)$")
LABELS = {
    "inclusion": "inclusions",
    "exclusion": "exclusions",
    "coding note": "coding_note",
    "coded elsewhere": "elsewhere_list",
}
LABEL = re.compile(r"^(?P<label>Inclusions?|Exclusions?|Coding Note|Coded Elsewhere)\s*:\s*(?P<rest>\S.*)?$")
# "(CA40)", "(1A10‑1A1Z)" -- the dash is U+2011 in the PDF
REF = re.compile(r"\((?P<a>[0-9A-Z]{4,5}(?:\.[0-9A-Z]{1,2})?)(?:\s*[-‑–]\s*(?P<b>[0-9A-Z]{4,5}(?:\.[0-9A-Z]{1,2})?))?\)\s*$")
# A term that ends like this continues on the next line.
DANGLING = re.compile(
    r"(?:[,;]|\b(?:of|the|or|and|with|without|due|in|for|to|by|on|other|non|not|specified|"
    r"associated|acquired|during|after|following|unspecified|type))\s*$",
    re.I,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ws(s: str) -> str:
    return " ".join(s.split())


def expand(a: str, b: str | None, mms: MMS) -> list[str]:
    """A code or an inclusive code range, limited to codes in the release.

    Ranges wider than a few dozen codes name a whole block or chapter and are
    too vague to be worth anything as an alias.
    """
    if b is None:
        return [a] if a in mms else []
    codes = [c for c in sorted(mms.nodes) if a <= c <= b and "." not in c]
    return codes if len(codes) <= 60 else []


def parse_print(text_path: Path, mms: MMS) -> tuple[dict[str, dict], Counter]:
    """Walk the print text one line at a time."""
    out: dict[str, dict] = defaultdict(lambda: {"definition": [], "inclusions": [], "elsewhere": [], "coding_note": []})
    stats: Counter = Counter()
    cur: str | None = None
    label: str | None = None
    pending = ""  # a term that may continue on the next line

    def flush() -> None:
        nonlocal pending
        term = ws(pending)
        pending = ""
        if not term:
            return
        if label == "inclusions":
            if cur is not None:
                out[cur]["inclusions"].append(term)
            return
        # Exclusion / "coded elsewhere" term: it belongs to the code in
        # brackets.  A term may carry more than one bracket, e.g.
        # "tuberculous cystitis (NHEA) (1B12.5)": take the last bracket that
        # is a code in this release.
        refs = list(REF.finditer(term))
        for m in reversed(refs):
            codes = expand(m.group("a"), m.group("b"), mms)
            if codes:
                text = ws(term[: refs[0].start()])
                if text:
                    for c in codes:
                        out[c]["elsewhere"].append(text)
                return

    def set_label(name: str, rest: str | None) -> None:
        nonlocal label, pending
        label = LABELS[name.rstrip("s").lower()]
        if rest:
            if label == "coding_note":
                if cur is not None:
                    out[cur]["coding_note"].append(ws(rest))
            else:
                pending = rest

    def term_line(body: str) -> None:
        nonlocal pending
        stats["term_lines"] += 1
        if label == "coding_note":
            if cur is not None:
                out[cur]["coding_note"].append(body)
            return
        if REF.fullmatch(body) and pending:  # the bracket wrapped onto its own line
            pending += " " + body
        elif label != "inclusions" and pending and not REF.search(pending):
            pending += " " + body  # "Circumstances associated with a surgical or other medical (NE80)"
        elif pending and DANGLING.search(pending):
            pending += " " + body
        else:
            flush()
            pending = body

    lines = text_path.read_text(encoding="utf-8").split("\n")
    n = len(lines)
    i = 0
    while i < n:
        raw = lines[i].replace("\f", "")
        i += 1
        body = raw.strip()
        if not body or FOOTER.match(raw):
            continue

        # A code line may carry a single leading space (it depends on the page).
        m = CODE_LINE.match(raw)
        if m and m.group(1) in mms:
            flush()
            cur = m.group(1)
            label = None
            stats["codes"] += 1
            # the title may wrap onto the next line(s)
            have, want = ws(m.group(2)), ws(mms.nodes[cur].title)
            while have != want and want.startswith(have) and i < n:
                nxt = ws(lines[i].replace("\f", ""))
                i += 1
                if nxt and want.startswith(have + " " + nxt):
                    have += " " + nxt
                    continue
                if nxt:  # not a title continuation after all
                    out[cur]["definition"].append(nxt)
                break
            continue

        if raw[0] in " \t":
            # indented: definition text, a label inside the entry, or a term
            lab = LABEL.match(body)
            if lab:
                flush()
                set_label(lab.group("label"), lab.group("rest"))
            elif label is None:
                if cur is not None:
                    out[cur]["definition"].append(body)
            else:
                term_line(body)
            continue

        # flush with the margin
        flush()
        lab = LABEL.match(body)
        if lab and cur is not None:
            set_label(lab.group("label"), lab.group("rest"))
            continue
        # anything else at the margin is a chapter or block heading
        cur, label = None, None
    flush()
    return out, stats


def parse_tabulation(path: Path) -> dict[str, dict]:
    """Code -> chapter title and the titles of the blocks above it."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    header = rows[0]
    col = {name: header.index(name) for name in ("Foundation URI", "Code", "BlockId", "Title", "ClassKind", "Parent")}
    by_uri: dict[str, dict] = {}
    for r in rows[1:]:
        if len(r) <= max(col.values()) or not r[col["Foundation URI"]]:
            continue
        by_uri[r[col["Foundation URI"]]] = {
            "code": r[col["Code"]],
            "title": re.sub(r"^(- )*", "", r[col["Title"]].strip('"')).strip(),
            "kind": r[col["ClassKind"]],
            "parent": r[col["Parent"]],
        }
    out: dict[str, dict] = {}
    for e in by_uri.values():
        if e["kind"] != "category" or not e["code"]:
            continue
        blocks, chapter, p = [], "", e["parent"]
        while p in by_uri:
            k = by_uri[p]
            if k["kind"] == "chapter":
                chapter = k["title"]
            elif k["kind"] == "block":
                blocks.append(k["title"])
            p = k["parent"]
        out[normalize(e["code"])] = {"chapter": chapter, "blocks": list(reversed(blocks))}
    return out


def inclusion_terms(parts: list[str], definition: str) -> list[str]:
    """Join wrapped PDF lines only when the entire term repeats the definition."""
    joined = " ".join(parts)
    return [joined] if len(parts) > 1 and joined.casefold() == definition.casefold() else parts


def main(argv: list[str]) -> int:
    src = Path(argv[1])
    out_dir = Path(argv[2]) if len(argv) > 2 else ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aliases").mkdir(exist_ok=True)
    mms = MMS.load(ROOT / "public/data/mms-2026-01.json")

    text_path = src / "print" / "mms.txt"
    tab_path = src / "simple" / "SimpleTabulation-ICD-11-MMS-en.txt"
    parsed, stats = parse_print(text_path, mms)
    hier = parse_tabulation(tab_path)

    counts: Counter = Counter()
    with open(out_dir / "who_text.jsonl", "w", encoding="utf-8") as ft, open(
        out_dir / "aliases" / "who.jsonl", "w", encoding="utf-8"
    ) as fa:
        for code in sorted(mms.nodes):
            e = parsed.get(code)
            if not e:
                continue
            row = {
                "code": code,
                "definition": " ".join(e["definition"]),
                "inclusions": inclusion_terms(e["inclusions"], " ".join(e["definition"])),
                "elsewhere": e["elsewhere"],
                "coding_note": " ".join(e["coding_note"]),
            }
            if code in hier:
                row.update(hier[code])
            counts["definition"] += bool(row["definition"])
            counts["coding_note"] += bool(row["coding_note"])
            counts["inclusions"] += len(row["inclusions"])
            counts["elsewhere"] += len(row["elsewhere"])
            ft.write(json.dumps(row, ensure_ascii=False) + "\n")
            for t in row["inclusions"]:
                fa.write(json.dumps({"code": code, "alias": t, "src": "who-inclusion"}, ensure_ascii=False) + "\n")
            for t in row["elsewhere"]:
                fa.write(json.dumps({"code": code, "alias": t, "src": "who-exclusion"}, ensure_ascii=False) + "\n")

    missing = [c for c in mms.nodes if c not in parsed]
    print(f"codes with an entry in the print text: {stats['codes']} / {len(mms)}; missing e.g. {missing[:8]}")
    print(f"  definitions {counts['definition']}, coding notes {counts['coding_note']}, "
          f"inclusion terms {counts['inclusions']}, terms coded elsewhere {counts['elsewhere']}")
    print(f"  codes with hierarchy from the tabulation file: {len(hier)}")
    prov = {
        "source": "WHO ICD-11 MMS 2026-01 release files, https://icdcdn.who.int/static/releasefiles/2026-01/",
        "files": ["print-ICD-11-MMS-en.zip", "SimpleTabulation-ICD-11-MMS-en.zip"],
        "license": "CC BY-ND 3.0 IGO; terms copied verbatim",
        "print_text_sha256": sha256(text_path),
        "tabulation_sha256": sha256(tab_path),
    }
    (out_dir / "who_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
