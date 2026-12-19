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
from concurrent.futures import Future, ThreadPoolExecutor, wait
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
        if not Client.has_key(model.provider):
            continue
        for attempt in range(2):
            try:
                r = client.complete(model, [{"role": "user", "content": "Reply with the word OK."}], 300)
                seen.append(f"{model.provider}/{model.name}: ok in {r.seconds:.1f}s")
                return model, seen
            except LLMError as e:
                seen.append(f"{model.provider}/{model.name}: {e.kind} {e.detail[:80]}".rstrip())
                if e.kind in FATAL or attempt == 1:
                    break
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
        self._rows: dict[str, dict] = {}
        self._order: list[str] = []
        self.failures = 0  # in a row
        self.stopped: str | None = None

    def write(self) -> None:
        """Rewrite the whole file atomically; a crash leaves the previous version."""
        rows = [self._rows[i] for i in self._order]
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_name(self.out_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(self.out_path)

    def record(self, note: dict, d: Decision) -> None:
        with self._lock:
            self._rows[note["id"]] = {"id": note["id"], "codes": self.clean(d.codes)}
            if self.log:
                self.log.write(
                    json.dumps(
                        {
                            "id": note["id"],
                            "codes": d.codes,
                            "source": d.source,
                            "patient": d.patient,
                            "why": d.why,
                            "model": d.model,
                            "cost": round(d.cost, 6),
                            "seconds": round(d.seconds, 2),
                            "extracted": d.extracted,
                            "guessed": d.guessed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                self.log.flush()

    def clean(self, codes: list[str]) -> list[str]:
        """The last line of defence: valid, leaf, at most three, never empty."""
        out = self.coder.valid(codes)
        return out or [self.coder.local.fallback]

    def _local(self, note: dict) -> Decision:
        return Decision(self.coder.local.predict(note["text"]) or [self.coder.local.fallback], "local")

    def _work(self, note: dict) -> tuple[dict, Decision]:
        try:
            return note, self.coder.decide(note["text"], exclude=note.get("exclude"))
        except LLMError as e:
            why = f"model path stopped: {e}"
            if e.kind in FATAL:
                with self._lock:
                    self.stopped = self.stopped or f"{e.kind}: {e.detail[:120]}"
            return note, Decision(self._local(note).codes, "local", why=why, ok=False)
        except Exception as e:  # nothing may take a whole run down with it
            return note, Decision(self._local(note).codes, "local", why=f"unexpected {type(e).__name__}: {e}"[:200], ok=False)

    def run(self, notes: list[dict]) -> dict:
        t0 = time.monotonic()
        deadline = t0 + self.time_limit
        # 1. Every note gets its lexical answer on disk before anything else.
        for n in notes:
            self._order.append(n["id"])
            self.record(n, self._local(n))
        self.write()
        summary: dict = {"notes": len(notes), "local_seconds": round(time.monotonic() - t0, 1)}
        if not self.coder.online:
            summary["source"] = "local"
            return summary

        # 2. Improve on it with the model, a few notes at a time.
        upgraded = 0
        it = iter(notes)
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
                done, pending = wait(pending, timeout=0.5)
                for fut in done:
                    n, d = fut.result()
                    if d.source != "local":
                        upgraded += 1
                    self.record(n, d)
                with self._lock:
                    # a run of failures usually means the proxy or the key is done with us
                    self.failures = self.failures + sum(1 for f in done if not f.result()[1].ok)
                    if all(f.result()[1].ok for f in done):
                        self.failures = 0
                    if self.failures >= 8 and self.stopped is None:
                        self.stopped = f"{self.failures} failures in a row"
                self.write()

        b = self.coder.client.budget
        summary.update(
            source="model" if upgraded else "local",
            upgraded=upgraded,
            usd=round(b.spent, 4),
            calls=b.calls,
            stopped=self.stopped,
            seconds=round(time.monotonic() - t0, 1),
        )
        return summary
