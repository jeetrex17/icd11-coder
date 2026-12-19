"""Command line: ``python -m icdcoder IN.jsonl OUT.jsonl``

Reads ``{"id", "text"}`` lines and writes ``{"id", "codes": [...]}`` lines,
best code first, at most three.  Every input id gets a line.

With ``OPENAI_API_KEY`` or ``ANTHROPIC_API_KEY`` set (and ``HTTPS_PROXY`` if
the network needs one) the lexical answer is improved with two small model
calls per note, inside a hard budget; without a key the lexical answer stands.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__
from .aliases import load_aliases
from .coder import Coder, load_conventions
from .index import CodeIndex
from .llm import Budget, Client, parse_chain
from .local import LocalCoder
from .mms import MMS
from .runner import Runner, probe

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MMS = REPO / "public/data/mms-2026-01.json"
ALIAS_DIR = REPO / "data/aliases"
CONVENTIONS = REPO / "data/conventions.jsonl"
DEFAULT_BUDGET_USD = 0.70  # of the US$1 the graded run allows; leaves room for estimate error
DEFAULT_TIME_LIMIT_S = 3000.0  # 50 of the 60 minutes


def read_notes(path: str | Path) -> list[dict]:
    notes = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: not JSON ({e})") from None
            notes.append({"id": r.get("id"), "text": r.get("text") or "", "exclude": r.get("exclude")})
    return notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="icdcoder")
    ap.add_argument("input", nargs="?", default="/in/notes.jsonl")
    ap.add_argument("output", nargs="?", default="/out/predictions.jsonl")
    ap.add_argument("--mms", default=str(DEFAULT_MMS))
    ap.add_argument("--aliases", action="append", help="alias JSONL file (default: data/aliases/*.jsonl)")
    ap.add_argument("--log", help="write per-note diagnostics (JSONL) here")
    ap.add_argument("--no-llm", action="store_true", help="never call a model")
    ap.add_argument("--no-extract", action="store_true", help="skip the extraction call; one call per note")
    ap.add_argument("--models", default=os.environ.get("ICDCODER_MODELS"), help="provider:model,... (env ICDCODER_MODELS)")
    ap.add_argument("--budget", type=float, default=float(os.environ.get("ICDCODER_BUDGET_USD", DEFAULT_BUDGET_USD)))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("ICDCODER_WORKERS", 8)))
    ap.add_argument("--time-limit", type=float, default=float(os.environ.get("ICDCODER_TIME_LIMIT_S", DEFAULT_TIME_LIMIT_S)))
    ap.add_argument("--candidates", type=int, default=220, help="max codes in the candidate list")
    ap.add_argument("--effort", default="low/high", help="reasoning effort for extract/select, e.g. low/high")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)

    t0 = time.monotonic()
    notes = read_notes(a.input)
    mms = MMS.load(a.mms)
    alias_files = [Path(p) for p in (a.aliases or sorted(ALIAS_DIR.glob("*.jsonl")))]
    coder = Coder(mms, LocalCoder(mms, CodeIndex(mms, load_aliases(alias_files))), load_conventions(CONVENTIONS))
    coder.extract = not a.no_extract
    coder.max_codes = a.candidates
    coder.extract_effort, _, coder.select_effort = a.effort.partition("/")

    say = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    say(f"{len(notes)} notes; index built in {time.monotonic() - t0:.1f}s")

    if not a.no_llm:
        client = Client(Budget(a.budget))
        model, tried = probe(client, parse_chain(a.models))
        for line in tried:
            say("  " + line)
        if model:
            coder.attach_model(client, model)
            say(f"using {model.provider}/{model.name}; budget ${a.budget:.2f}")
        else:
            say("no usable model: coding without one")

    log = open(a.log, "w", encoding="utf-8") if a.log else None
    summary = Runner(coder, a.output, workers=a.workers, time_limit=a.time_limit, log=log).run(notes)
    if log:
        log.close()
    say(f"{summary['notes']} notes -> {a.output}: " + json.dumps(summary))
    # running spend across every run, so a development budget can be kept
    ledger = os.environ.get("ICDCODER_LEDGER")
    if ledger and coder.client:
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": os.environ.get("ICDCODER_TAG", ""),
                                "model": coder.model.name if coder.model else None, "notes": len(notes),
                                "calls": coder.client.budget.calls, "usd": round(coder.client.budget.spent, 6)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
