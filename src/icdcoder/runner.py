"""Runs the coder over a notes file the way the graded run needs it.

Three properties matter more than raw accuracy here.  Every input id gets a
line even if everything else fails (more than 10% missing is a rejection), so
the lexical answer for every note is written before any model call is made.
Predictions are rewritten as they improve, atomically, so a crash leaves a
complete file.  And the model path is bounded by money and by the clock: a
call that cannot be afforded is never made, and past a deadline the lexical
answers stand.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from .coder import Coder, Decision
from .llm import Client, LLMError, Model

# Errors that mean "this model or this key will not work for any note".
FATAL = ("auth", "missing", "budget")


def probe(client: Client, chain: tuple[Model, ...]) -> tuple[Model | None, list[str]]:
    """The first model in ``chain`` that answers a one-line request.

    A bad key or an unknown model is skipped for good; rate limiting and
    timeouts get one retry.  Costs a fraction of a cent.
    """
    seen: list[str] = []
    for model in chain:
        if model.provider in client.unavailable or not Client.has_key(model.provider):
            continue
        for attempt in range(2):
            if client.deadline is not None and time.monotonic() >= client.deadline:
                return None, seen
            try:
                r = client.complete(model, [{"role": "user", "content": "Reply with the word OK."}], 300)
                seen.append(f"{model.provider}/{model.name}: ok in {r.seconds:.1f}s")
                return model, seen
            except LLMError as e:
                # Error bodies may echo the key or the note.
                seen.append(f"{model.provider}/{model.name}: {e.kind}")
                if e.kind == "refused" or (e.kind == "auth" and e.detail == "HTTP 401"):
                    client.unavailable = client.unavailable | {model.provider}
                if e.kind not in ("rate", "timeout", "transport") or attempt == 1:
                    break
                if client.deadline is not None and time.monotonic() + 2 >= client.deadline:
                    return None, seen
                time.sleep(2)
    return None, seen


class Runner:
    def __init__(
        self, coder: Coder, out_path: str | Path, workers: int = 8, time_limit: float = 3000.0, log=None
    ) -> None:
        self.coder = coder
        self.out_path = Path(out_path)
        self.workers = workers
        self.time_limit = time_limit
        self.log = log
        self._lock = threading.Lock()
        self._rows: dict[str | int | float, dict] = {}
        self._order: list[str | int | float] = []
        self.failures = 0  # in a row
        self.stopped: str | None = None

    def write(self) -> None:
        """Rewrite the whole file atomically; a crash leaves the previous version."""
        rows = [self._rows[i] for i in self._order]
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_name(self.out_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.replace(self.out_path)

    def record(self, note: dict, d: Decision) -> None:
        with self._lock:
            codes = self.clean(d.codes)
            self._rows[note["id"]] = {"id": note["id"], "codes": codes}
            if self.log:
                self.log.write(
                    json.dumps(
                        {
                            "id": note["id"],
                            "codes": codes,
                            "review_reason": self.review_reason(codes, d.source),
                            "source": d.source,
                            "patient": d.patient,
                            "why": d.why,
                            "model": d.model,
                            "cost": round(d.cost, 6),
                            "seconds": round(d.seconds, 2),
                            "extracted": d.extracted,
                            "guessed": d.guessed,
                            "raw": d.raw,
                            "background": d.background,
                            "alternatives": d.alternatives,
                            "semantic": d.semantic,
                            "second": d.second,
                        },
                    )
                    + "\n"
                )
                self.log.flush()

    @staticmethod
    def review_reason(codes: list[str], source: str) -> str:
        if codes == ["QF4Z"]:
            return "no_specific_match"
        return "local_only" if source == "local" else "model_suggestion"

    def _summary(self, summary: dict) -> dict:
        # Count the final rows, excluding placeholders replaced by the model.
        count = sum(row["codes"] == ["QF4Z"] for row in self._rows.values())
        return {**summary, "unspecified_contact": count}

    def clean(self, codes: list[str]) -> list[str]:
        """The last line of defence: valid, at most three, never empty."""
        out = self.coder.valid(codes)
        return out or [self.coder.local.fallback]

    def _local(self, note: dict) -> Decision:
        try:
            return Decision(self.coder.local.predict(note["text"]) or [self.coder.local.fallback], "local")
        except Exception as exc:
            # A single unreadable note must not lose the rest of the batch.
            # The message may contain note text. Retain only the error type.
            return Decision([self.coder.local.fallback], "local", why=f"local error: {type(exc).__name__}", ok=False)

    def _work(self, note: dict) -> tuple[dict, Decision]:
        with self._lock:
            fallback = self._rows[note["id"]]["codes"]
            if self.stopped is not None:
                return note, Decision(fallback, "local", why="model path stopped", ok=False)
            self.coder.notes_left = max(0, self.coder.notes_left - 1)
        try:
            return note, self.coder.decide(note["text"], exclude=note.get("exclude"))
        except LLMError as e:
            why = f"model path stopped: {e.kind}"
            if e.kind in FATAL:
                with self._lock:
                    self.stopped = self.stopped or e.kind
        except Exception as e:  # nothing may take a whole run down with it
            why = f"unexpected {type(e).__name__}"
        return note, Decision(fallback, "local", why=why, ok=False)

    def run(self, notes: list[dict], prepare: Callable[[float], None] | None = None) -> dict:
        t0 = time.monotonic()
        deadline = t0 + self.time_limit
        # 1. Every note gets its lexical answer on disk before anything else.
        local_errors = 0
        for n in notes:
            self._order.append(n["id"])
            decision = self._local(n)
            local_errors += int(not decision.ok)
            self.record(n, decision)
        self.write()
        summary: dict = {
            "notes": len(notes),
            "local_errors": local_errors,
            "local_seconds": round(time.monotonic() - t0, 1),
        }
        if notes and prepare and time.monotonic() < deadline:
            prepare(deadline)
        if not self.coder.online:
            summary["source"] = "local"
            return self._summary(summary)

        # 2. Improve on it with the model, a few notes at a time.
        upgraded = self._upgrade(notes, deadline)
        b = self.coder.client.budget
        summary.update(
            source="model" if upgraded else "local",
            upgraded=upgraded,
            usd=round(b.spent, 4),
            calls=b.calls,
            stopped=self.stopped,
            seconds=round(time.monotonic() - t0, 1),
        )
        return self._summary(summary)

    def _upgrade(self, notes: list[dict], deadline: float) -> int:
        upgraded = 0

        # A capped run can stop mid-queue. Give notes without a usable
        # local answer the first attempts. Keep disk order independent.
        def priority(note: dict) -> bool:
            return self._rows[note["id"]]["codes"] != ["QF4Z"]

        queue = sorted((n for n in notes if n["text"].strip()), key=priority)
        self.coder.notes_left = len(queue)
        it = iter(queue)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            pending: set[Future] = set()
            while True:
                while self.stopped is None and len(pending) < self.workers * 2:
                    n = next(it, None)
                    if n is None:
                        break
                    if time.monotonic() > deadline:
                        with self._lock:
                            self.stopped = "deadline"
                        break
                    pending.add(pool.submit(self._work, n))
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    n, d = fut.result()
                    if d.source != "local":
                        upgraded += 1
                    self.record(n, d)
                    self.failures = 0 if d.ok else self.failures + 1
                    if self.failures >= 8:
                        with self._lock:
                            self.stopped = self.stopped or f"{self.failures} failures in a row"
                if done:
                    self.write()
        return upgraded
