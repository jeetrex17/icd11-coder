"""Puts the two paths together: what to code a note, and why.

Every note first gets a no-key answer from the lexical coder.  When a model
is available, two small calls try to improve on it: one extracts the
diagnosis in plain clinical English (which drives retrieval a second time),
one chooses between the candidate codes.  Anything the model path fails on
leaves the lexical answer in place.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

from .candidates import selection_outline
from .llm import Client, LLMError, Model
from .local import LocalCoder
from .mms import MMS
from .patient import read_patient
from .prompts import CODE_SYSTEM, CODE_USER, EXTRACT_SYSTEM, EXTRACT_USER, fill, json_object, strings

# Errors that mean "this model or this key will not work for anyone", so the
# caller should stop using the model path rather than fall back per note.
FATAL = ("auth", "missing", "budget", "refused", "deadline")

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
    raw: list[str] = field(default_factory=list)  # the model's codes before any filtering (diagnostics)
    background: list[str] = field(default_factory=list)  # codes of subtrees the note mentions only as background
    alternatives: list[str] = field(default_factory=list)  # retrieval's picks, best subtree first (diagnostics)
    semantic: list[str] = field(default_factory=list)  # codes semantic retrieval added to the candidates
    second: str = ""  # the other provider's first choice, when it differed


def rank_choices(mms: MMS, primary: list[str], second: str | None, support: list[str]) -> list[str]:
    """Prefer a corroborated specific second opinion to an unspecified first one."""
    first = primary[0]
    pair = [first]
    if second and second != first:
        backed = second in support and not mms.nodes[second].residual and not mms.is_unspecified(second)
        pair = [second, first] if backed and mms.is_unspecified(first) else [first, second]
    options = list(dict.fromkeys(pair + mms.residual_twin(first) + primary[1:]))
    parent = mms.parent.get(options[0])
    if parent and len(options) >= 2 and mms.parent.get(options[1]) == parent:
        # Two sibling subtypes may both depend on detail absent from the note.
        default = mms.default_leaf(parent)
        if default not in options[:2]:
            return [*options[:2], default]
    return options[:3]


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
        self.embed_index = None  # EmbedIndex: semantic retrieval of the extracted diagnoses
        self.embed_k = 5  # codes per extracted diagnosis
        self.second: Model | None = None  # a model from the other provider, asked the same question
        self.second_allowance = 0.30  # USD the second opinions may use out of the run's budget
        self.second_spent = 0.0
        self.notes_left = 0  # set by the runner: notes the first model has still to answer
        self.note_reserve = 0.0018  # USD kept back for each of them; a note costs 0.0009 to 0.0015
        self._second_lock = threading.Lock()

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

    def semantic_codes(self, phrases: list[str]) -> list[str]:
        """Codes whose title or WHO term is closest in meaning to each phrase.

        Lexical retrieval misses a diagnosis worded unlike its title; this
        finds it.  Needs the shipped index and an OpenAI key; a failure here
        costs nothing but the extra candidates."""
        if not phrases or self.embed_index is None or self.client is None or not Client.has_key("openai"):
            return []
        try:
            vectors = self.client.embed(phrases, model=self.embed_index.model, dims=self.embed_index.dims)
        except LLMError:
            return []
        out: list[str] = []
        for v in vectors:
            for c, _ in self.embed_index.search(v, self.embed_k):
                c = self.mms.clean(c)
                if c and c not in out:
                    out.append(c)
        return out

    def second_opinion(self, prompt: str, first: str, is_background) -> tuple[str | None, float]:
        """The other provider's first choice from the same candidates, if it differs.

        The optional call has its own allowance. If it fails we keep the
        primary answer."""
        if self.second is None or self.client is None:
            return None, 0.0
        with self._second_lock:
            # the first model's answers come first: never spend what the rest of the notes need
            kept_back = self.notes_left * self.note_reserve
            if self.second_spent >= self.second_allowance or self.client.budget.spent + kept_back > self.client.budget.limit:
                return None, 0.0
            self.second_spent += 0.0015  # about one call, corrected below
        cost = 0.0
        try:
            r = self.client.complete(self.second, [{"role": "user", "content": prompt}], CODE_TOKENS, system=CODE_SYSTEM, effort=self.select_effort)
            cost = r.cost
            codes = [c for c in self.valid(strings(json_object(r.text).get("codes"), 3)) if not is_background(c)]
            return (codes[0] if codes and codes[0] != first else None), cost
        except (LLMError, ValueError):  # keep the first answer if the optional call fails
            return None, cost
        finally:
            with self._second_lock:
                self.second_spent += cost - 0.0015

    def decide(self, text: str, exclude: str | None = None) -> Decision:
        t0 = time.monotonic()
        if not self.online:
            return Decision(self.local.predict(text), "local", read_patient(text).describe() or "not stated")
        an = self.local.analyse(text)
        an0 = an  # the note's own reading, before any model phrases are added
        if not text.strip():
            return Decision([self.local.fallback], "local", why="empty input")
        who = an.patient.describe() or "not stated"

        cost = 0.0
        extra: list[str] = []
        add: list[str] = []
        guessed: list[str] = []
        sem: list[str] = []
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
                # Do not pay for a second stage after an exhausted timeout
                # or empty reply. The runner retains the local prediction.
                if isinstance(e, LLMError) and e.kind in (*FATAL, "timeout", "empty", "truncated"):
                    raise
                extra, add = [], []
            sem = self.semantic_codes(strings(obj.get("diagnosis"), 3) if extra else [])
            if extra or add or sem:
                an = self.local.analyse(text, extra=extra, add=add, promote=sem)

        cand = selection_outline(self.mms, an, sem, self.max_codes)
        prompt = fill(CODE_USER, patient=who, text=text, outline=cand, conventions=self.convention_lines(exclude))
        try:
            r = self.client.complete(
                self.model,
                [{"role": "user", "content": prompt}],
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
            return Decision(self.local.predict(text), "local", who, why=f"model path failed: {e}", cost=cost, seconds=time.monotonic() - t0, ok=False)

        # A code the note mentions only as history, a stable comorbidity or a
        # plan is not what the visit was for, whatever the model put in its
        # later slots ("HTN stable on amlodipine" is in every second note).
        # Dropped unless that is all the model returned.
        raw = list(model_codes)
        # Background is read from the note itself as well: the extraction
        # stage's English phrases can name a stable comorbidity as a plain
        # diagnosis and so hide its "stable on ..." cue (DECISIONS.md entry 24).
        def background(c: str) -> bool:
            return self.local.is_background(an, c) or self.local.is_background(an0, c)

        fg = [c for c in model_codes if not background(c)]
        if fg:
            model_codes = fg
        if not model_codes:
            return Decision(self.local.predict(text), "local", who, why="model returned no valid code", model=self.model.name, cost=cost, extracted=extra, guessed=guessed, ok=False)
        other, other_cost = self.second_opinion(prompt, model_codes[0], background)
        cost += other_cost
        alternatives = [u.best for u in an.units if not u.background and not background(u.best)]
        codes = rank_choices(self.mms, model_codes, other, sem + alternatives[:5])
        source = "model"
        if self.keep_local and alternatives and len(codes) < 3 and alternatives[0] not in codes:
            codes.append(alternatives[0])
            source = "model+local"
        for c in alternatives:
            if len(codes) >= 3:
                break
            if c not in codes:
                codes.append(c)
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
            raw=raw,
            background=[c for c in raw if background(c)],
            alternatives=alternatives[:5],
            semantic=sem,
            second=other or "",
        )


def load_conventions(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
