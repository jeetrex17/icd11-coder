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
import math
import os
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from . import __version__
from .aliases import load_aliases
from .coder import Coder, load_conventions
from .embed import EmbedIndex
from .index import CodeIndex
from .llm import Budget, Client, parse_chain
from .local import LocalCoder
from .mms import MMS
from .runner import Runner, probe

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MMS = REPO / "public/data/mms-2026-01.json"
ALIAS_DIR = REPO / "data/aliases"
CONVENTIONS = REPO / "data/conventions.jsonl"
EMBED_DIR = REPO / "data/embed"
DEFAULT_BUDGET_USD = 0.70  # of the US$1 the graded run allows; leaves room for estimate error
DEFAULT_TIME_LIMIT_S = 3000.0  # 50 of the 60 minutes


def read_notes(path: str | Path, warn=None) -> list[dict]:
    """One note per input line.  Nothing in the file may stop the run: a
    byte-order mark is ignored, bytes that are not UTF-8 are replaced, a line
    without an object and a string or numeric id is skipped (and counted),
    and an id that comes twice is answered once."""
    notes: list[dict] = []
    seen: set = set()
    skipped = 0
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip().lstrip("\ufeff")
            if not line:
                continue
            try:
                r = json.loads(line)
            except (ValueError, RecursionError):
                r = None
            if not isinstance(r, dict):
                skipped += 1
                continue
            nid = r.get("id")
            # The scorer uses ids as dictionary keys and accepts strings or numbers.
            if type(nid) not in (str, int, float) or (isinstance(nid, float) and not math.isfinite(nid)) or nid in seen:
                skipped += 1
                continue
            seen.add(nid)
            text = r.get("text")
            notes.append({"id": nid, "text": text if isinstance(text, str) else "" if text is None else str(text), "exclude": r.get("exclude")})
    if skipped and warn:
        warn(f"{path}: {skipped} line(s) skipped (invalid record or repeated id)")
    return notes


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="icdcoder")
    ap.add_argument("input", nargs="?", default="/in/notes.jsonl")
    ap.add_argument("output", nargs="?", default="/out/predictions.jsonl")
    ap.add_argument("--mms", default=str(DEFAULT_MMS))
    ap.add_argument("--aliases", action="append", help="alias JSONL file (default: data/aliases/*.jsonl)")
    ap.add_argument("--log", help="write per-note diagnostics (JSONL) here")
    ap.add_argument("--no-llm", action="store_true", help="never call a model")
    ap.add_argument("--no-semantic", action="store_true", help="skip semantic retrieval of the extracted diagnoses")
    ap.add_argument("--no-second", action="store_true", help="skip the second opinion from the other provider")
    ap.add_argument("--no-extract", action="store_true", help="skip the extraction call; one call per note")
    ap.add_argument("--models", default=os.environ.get("ICDCODER_MODELS"), help="provider:model,... (env ICDCODER_MODELS)")
    ap.add_argument("--budget", type=float, default=float(os.environ.get("ICDCODER_BUDGET_USD", DEFAULT_BUDGET_USD)))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("ICDCODER_WORKERS", 8)))
    ap.add_argument("--time-limit", type=float, default=float(os.environ.get("ICDCODER_TIME_LIMIT_S", DEFAULT_TIME_LIMIT_S)))
    ap.add_argument("--candidates", type=int, default=220, help="max codes in the candidate list")
    ap.add_argument("--effort", default="low/high", help="reasoning effort for extract/select, e.g. low/high")
    ap.add_argument("--version", action="version", version=__version__)
    return ap.parse_args(argv)


def say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def prepare_models(coder: Coder, a: argparse.Namespace, budget: Budget, deadline: float) -> None:
    # Never spend the whole run discovering that the proxy is down.
    # Probes and inference share one ledger and one overall deadline.
    chain = parse_chain(a.models)
    check = Client(budget, timeout=8, retries=0)
    check.deadline = min(deadline, time.monotonic() + 90)
    model, tried = probe(check, chain)
    for line in tried:
        say("  " + line)
    if not model:
        say("no usable model: coding without one")
        return
    # A stalled endpoint gets one retry before the per-note fallback.
    client = Client(budget, timeout=30, retries=1)
    client.deadline = deadline
    coder.attach_model(client, model)
    say(f"using {model.provider}/{model.name}; budget ${a.budget:.2f}")
    if not a.no_second:
        other, _ = probe(check, tuple(m for m in chain if m.provider != model.provider))
        if other:
            coder.second = other
            say(f"second opinion from {other.provider}/{other.name}")
    if not a.no_semantic and "openai" not in check.unavailable and Client.has_key("openai") and EmbedIndex.available(EMBED_DIR):
        coder.embed_index = EmbedIndex(EMBED_DIR)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    t0 = time.monotonic()
    notes = read_notes(a.input, say)
    mms = MMS.load(a.mms)
    alias_files = [Path(p) for p in (a.aliases or sorted(ALIAS_DIR.glob("*.jsonl")))]
    coder = Coder(mms, LocalCoder(mms, CodeIndex(mms, load_aliases(alias_files))), load_conventions(CONVENTIONS))
    coder.extract = not a.no_extract
    coder.max_codes = a.candidates
    coder.extract_effort, _, coder.select_effort = a.effort.partition("/")

    say(f"{len(notes)} notes; index built in {time.monotonic() - t0:.1f}s")

    budget = Budget(a.budget)
    prepare = None if a.no_llm else partial(prepare_models, coder, a, budget)
    with open(a.log, "w", encoding="utf-8") if a.log else nullcontext() as log:
        remaining = a.time_limit - (time.monotonic() - t0)
        runner = Runner(coder, a.output, workers=a.workers, time_limit=remaining, log=log)
        summary = runner.run(notes, prepare=prepare)
    say(f"{summary['notes']} notes -> {a.output}: " + json.dumps(summary))
    if summary["unspecified_contact"]:
        say("Review required: standalone QF4Z is an unspecified placeholder, never an inferred diagnosis.")
    # running spend across every run, so a development budget can be kept
    ledger = os.environ.get("ICDCODER_LEDGER")
    if ledger and budget.calls:
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": os.environ.get("ICDCODER_TAG", ""),
                                "model": coder.model.name if coder.model else None, "notes": len(notes),
                                "calls": budget.calls, "usd": round(budget.spent, 6)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
