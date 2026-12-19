#!/usr/bin/env python3
"""Generate synonyms, short forms and abbreviations for every leaf code.

    python3 scripts/gen_aliases.py --out data/aliases/generated.jsonl --budget 0.45

WHO inclusion terms (data/aliases/who.jsonl) cover about 12,000 names for
18,375 codes.  What is missing is how a clinician writes the diagnosis:
"podo" for podoconiosis, "mossy foot", "sugar" for diabetes.  On the
held-out set the gold family was not even retrieved for a third of the
notes, and a named family is the first thing both the lexical rule and the
model's candidate list need.

A batch of codes goes in with its path and the WHO definition; the model
returns up to three names per code.  Every name is checked before it is
kept: it must add a word no ancestor's title has (a name that is only the
parent's words would make the child look *named* whenever the note says the
parent), it must not already be a name of another code, and it must not
repeat the code's own title.  The file records where each name came from.
Nothing is used until it has been measured on the held-out notes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder.aliases import load_aliases  # noqa: E402
from icdcoder.llm import Budget, Client, LLMError, PRICES  # noqa: E402
from icdcoder.mms import MMS  # noqa: E402
from icdcoder.prompts import fill, json_object  # noqa: E402
from icdcoder.text import terms  # noqa: E402

SYSTEM = "You know how clinicians word a diagnosis in a note. Reply with a JSON object only."
USER = """Below are ICD-11 categories, each with where it sits and what it means.

For EACH code, list up to {per_code} other names for exactly this condition that a clinician might write in a patient note: a synonym, a short form, an abbreviation, an older name, or a lay expression. Rules:
- A name must mean exactly this category: not something broader, not something narrower, not a sibling, not a cause and not a complication.
- 1 to 4 words, lower case, no ICD codes, no qualifiers like "unspecified" or "other specified" (the category carries them).
- Include the everyday abbreviation if there is one ("AMI", "DVT", "GORD").
- Leave the list empty if the title is already the only natural way to say it.

{items}

Return JSON only: {{"names": {{"CODE": ["name", ...], ...}}}}"""

ITEM = "{code}: {title}  (under: {path}){definition}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/aliases/generated.jsonl"))
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--per-code", type=int, default=3)
    ap.add_argument("--budget", type=float, default=0.45)
    ap.add_argument("--limit", type=int, default=0, help="only the first N codes (for a trial run)")
    ap.add_argument("--ledger", default=os.environ.get("ICDCODER_LEDGER", str(ROOT / "runs/spend.jsonl")))
    a = ap.parse_args()

    mms = MMS.load(ROOT / "public/data/mms-2026-01.json")
    have = load_aliases(sorted((ROOT / "data/aliases").glob("*.jsonl")))
    who_path = ROOT / "data/who_text.jsonl"
    who = {r["code"]: r for r in map(json.loads, open(who_path, encoding="utf-8"))} if who_path.exists() else {}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, set[str]] = {}
    if out.exists():  # resumes: codes already answered are not asked again
        for r in map(json.loads, open(out, encoding="utf-8")):
            done.setdefault(r["code"], set()).add(r["alias"])
    codes = [c for c in sorted(mms.nodes) if mms.is_leaf(c) and c not in done]
    if a.limit:
        codes = codes[: a.limit]

    # words every name of a code is checked against
    title = {c: set(terms(mms.nodes[c].title)) for c in mms.nodes}
    above = {c: set().union(*(title[x] for x in mms.ancestors(c))) if mms.parent.get(c) else set() for c in codes}
    owner: dict[str, str] = {}
    for c, names in have.items():
        for n in names:
            owner.setdefault(" ".join(terms(n)), c)
    owner.update({" ".join(title[c]): c for c in mms.nodes})

    batches = [codes[i : i + a.batch] for i in range(0, len(codes), a.batch)]
    lock = threading.Lock()
    client = Client(Budget(a.budget), timeout=90)
    kept = dropped = 0

    def run(batch: list[str]) -> None:
        nonlocal kept, dropped
        items = []
        for c in batch:
            n = mms.nodes[c]
            d = (who.get(c, {}).get("definition") or "")[:220]
            items.append(fill(ITEM, code=c, title=n.title, path=" > ".join(mms.nodes[x].title for x in mms.path(c)[:-1]) or "top level", definition=f"  means: {d}" if d else ""))
        prompt = fill(USER, per_code=str(a.per_code), items="\n".join(items))
        try:
            r = client.complete(PRICES[a.model], [{"role": "user", "content": prompt}], 200 * len(batch), system=SYSTEM, effort="none")
            names = json_object(r.text).get("names") or {}
        except (LLMError, ValueError) as e:
            print(f"batch {batch[0]}..{batch[-1]} failed: {e}", file=sys.stderr)
            return
        rows = []
        for c in batch:
            for name in names.get(c) or []:
                if not isinstance(name, str):
                    continue
                name = " ".join(terms(name.lower()))
                if not name or len(name) > 60:
                    continue
                t = set(name.split())
                if name in done.get(c, ()) or t <= title[c] or (above[c] and t <= above[c]):
                    continue  # repeats the title, or is only the parent's words
                if name in owner and owner[name] != c:
                    dropped += 1
                    continue  # already names another code
                owner[name] = c
                done.setdefault(c, set()).add(name)
                rows.append({"code": c, "alias": name, "src": "llm-generated"})
        with lock:
            if rows:
                with open(out, "a", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += len(rows)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, batches))
    spent = client.budget.spent
    if spent and a.ledger:
        with open(a.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": "gen-aliases", "model": a.model, "codes": len(codes), "calls": client.budget.calls, "usd": round(spent, 6)}) + "\n")
    print(f"{len(codes)} codes in {len(batches)} calls; kept {kept} names, {dropped} already taken; {time.monotonic() - t0:.0f}s; ${spent:.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
