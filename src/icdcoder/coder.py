"""Puts the two paths together: what to code a note, and why.

Every note first gets a no-key answer from the lexical coder.  When a model
is available, two small calls try to improve on it: one extracts the
diagnosis in plain clinical English (which drives retrieval a second time),
one chooses between the candidate codes.  Anything the model path fails on
leaves the lexical answer in place.
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

from .candidates import outline
from .llm import Client, LLMError, Model
from .local import LocalCoder
from .mms import MMS
from .prompts import CODE_SYSTEM, CODE_USER, EXTRACT_SYSTEM, EXTRACT_USER, fill, json_object, strings

# Errors that mean "this model or this key will not work for anyone", so the
# caller should stop using the model path rather than fall back per note.
FATAL = ("auth", "missing", "budget")

# Output caps.  They include a reasoning model's thinking tokens (gpt-6-luna
# spends 300-500 of them even at low effort), and only tokens actually
# generated are billed, so these are set generously.
EXTRACT_TOKENS = 1500
CODE_TOKENS = 2000


@dataclass
class Decision:
    codes: list[str]
    source: str  # local | model | model+local
    patient: str = ""
    why: str = ""
    model: str = ""
    cost: float = 0.0
    seconds: float = 0.0
    extracted: list[str] = field(default_factory=list)
    guessed: list[str] = field(default_factory=list)  # codes the extraction stage proposed
    ok: bool = True  # False when the model path failed and the lexical answer stood


class Coder:
    def __init__(self, mms: MMS, local: LocalCoder, conventions: Iterable[dict] = ()) -> None:
        self.mms = mms
        self.local = local
        self.conventions = list(conventions)
        self.client: Client | None = None
        self.model: Model | None = None
        self.extract = True  # stage 1 on/off
        self.extract_effort = "low"  # pulling phrases out of a note needs little deliberation
        self.select_effort = "high"  # choosing between candidate codes does; measured free on gpt-6-luna (DECISIONS.md entry 19)
        self.max_codes = 220  # candidate list size
        self.keep_local = True  # reserve the last slot for the lexical answer

    def attach_model(self, client: Client, model: Model) -> None:
        self.client, self.model = client, model

    @property
    def online(self) -> bool:
        return self.client is not None and self.model is not None

    def valid(self, codes: Iterable[str]) -> list[str]:
        """Codes that exist in the release, taken down to the "no further detail" code, deduplicated."""
        out: list[str] = []
        for c in codes:
            c = self.mms.clean(c)
            if c is None:
                continue
            if not self.mms.is_leaf(c):  # a parent does not count while a child fits; take the "no further detail" code
                c = self.mms.default_leaf(c)
            if c not in out:
                out.append(c)
        return out[:3]

    def convention_lines(self, exclude: str | None = None) -> str:
        rows = [c for c in self.conventions if c.get("note") != exclude]
        return "\n".join(f'- "{c["phrase"]}" -> {c["code"]} {self.mms.nodes[c["code"]].title}' for c in rows if c["code"] in self.mms)

    def decide(self, text: str, exclude: str | None = None) -> Decision:
        t0 = time.monotonic()
        an = self.local.analyse(text)
        local = an.predict() or [self.local.fallback]
        who = an.patient.describe() or "not stated"
        if not self.online:
            return Decision(local, "local", who)

        cost = 0.0
        extra: list[str] = []
        add: list[str] = []
        guessed: list[str] = []
        if self.extract:
            try:
                r = self.client.complete(
                    self.model,
                    [{"role": "user", "content": fill(EXTRACT_USER, text=text)}],
                    EXTRACT_TOKENS,
                    system=EXTRACT_SYSTEM,
                    effort=self.extract_effort,
                )
                obj = json_object(r.text)
                extra = strings(obj.get("diagnosis"), 3) + strings(obj.get("details"), 8)
                add = strings(obj.get("icd11"), 3)
                cost += r.cost
            except (LLMError, ValueError) as e:
                if isinstance(e, LLMError) and e.kind in FATAL:
                    raise
                extra, add = [], []
            if extra or add:
                an = self.local.analyse(text, extra=extra, add=add)
                local = an.predict() or local

        scores = {c: h.full for c, h in an.hits.items()}
        # A subtree the note mentions only as background is left out of the
        # list, unless it is all there is: the model cannot code "HTN stable
        # on amlodipine" as the visit if it never sees it.
        shown = [u for u in an.units if not u.background] or list(an.units)
        cand, n = outline(self.mms, shown, scores, max_codes=self.max_codes)
        try:
            r = self.client.complete(
                self.model,
                [{"role": "user", "content": fill(CODE_USER, patient=who, text=text, outline=cand, conventions=self.convention_lines(exclude))}],
                CODE_TOKENS,
                system=CODE_SYSTEM,
                effort=self.select_effort,
            )
            obj = json_object(r.text)
            model_codes = self.valid(strings(obj.get("codes"), 3))
            cost += r.cost
            guessed = add
        except (LLMError, ValueError) as e:
            if isinstance(e, LLMError) and e.kind in FATAL:
                raise
            return Decision(local, "local", who, why=f"model path failed: {e}", cost=cost, seconds=time.monotonic() - t0, ok=False)

        # A code the note mentions only as history, a stable comorbidity or a
        # plan is not what the visit was for, whatever the model put in its
        # later slots ("HTN stable on amlodipine" is in every second note).
        # Dropped unless that is all the model returned.
        fg = [c for c in model_codes if not self.local.is_background(an, c)]
        if fg:
            model_codes = fg
        if not model_codes:
            return Decision(local, "local", who, why="model returned no valid code", model=self.model.name, cost=cost, extracted=extra, guessed=guessed, ok=False)
        codes = list(model_codes)
        # the local answer, unless retrieval's best subtree was background only
        local_pick = next((u.best for u in an.units if not u.background), local[0])
        if self.keep_local and len(codes) < 3 and local_pick not in codes:
            codes.append(local_pick)
        source = "model+local" if local_pick in codes and local_pick not in model_codes else "model"
        return Decision(
            codes[:3],
            source,
            who,
            why=str(obj.get("why", ""))[:120],
            model=self.model.name,
            cost=cost,
            seconds=time.monotonic() - t0,
            extracted=extra,
            guessed=guessed,
        )


def load_conventions(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
