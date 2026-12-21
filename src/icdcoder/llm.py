"""Model calls over plain HTTPS, with a hard budget and a way to fail fast.

Two things about the graded run shape this file.  The network is reachable
only through an HTTPS proxy given in ``HTTPS_PROXY``, which urllib honours by
default exactly like the official SDKs.  And the whole run has one budget of
US$1 across both providers, with "a call that would pass it refused": so every
call is costed *before* it is made, from a token estimate that errs high, and
the running total is kept well under the limit.

No third-party packages on purpose (see DECISIONS.md entry 1).
"""
from __future__ import annotations

import http.client
import json
import math
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    provider: str  # "openai" or "anthropic"
    name: str
    in_price: float  # USD per 1M input tokens, list price
    out_price: float  # USD per 1M output tokens
    reasoning: bool = False  # reasoning models keep the default temperature

    def cost(self, in_tokens: float, out_tokens: float) -> float:
        return (in_tokens * self.in_price + out_tokens * self.out_price) / 1e6


# List prices in USD per 1M tokens as published on developers.openai.com and
# platform.claude.com in December 2026.  The chain is probed at run time and the
# first model that answers is used, so names that disappear do not matter;
# override with ICDCODER_MODELS="openai:gpt-6-luna,anthropic:claude-haiku-4-5".
# A model not listed here is costed at the dearest known price for its
# provider, which keeps the estimate on the safe side.
PRICES: dict[str, Model] = {
    m.name: m
    for m in (
        Model("openai", "gpt-6-luna", 0.10, 0.50, reasoning=True),
        Model("openai", "gpt-5.6-luna", 0.20, 1.20, reasoning=True),
        Model("openai", "gpt-5.4-nano", 0.20, 1.25, reasoning=True),
        Model("openai", "gpt-5.4-mini", 0.75, 4.50, reasoning=True),
        Model("openai", "gpt-6.1-terra", 1.00, 5.00, reasoning=True),
        Model("openai", "gpt-5.1", 1.25, 10.00, reasoning=True),
        Model("openai", "gpt-5.4", 2.50, 15.00, reasoning=True),
        Model("openai", "gpt-4.1-mini", 0.40, 1.60),
        Model("openai", "gpt-4.1", 2.00, 8.00),
        Model("openai", "gpt-4o-mini", 0.15, 0.60),
        Model("anthropic", "claude-haiku-3-5-20241022", 0.80, 4.00),
        Model("anthropic", "claude-3-5-haiku-latest", 0.80, 4.00),
        Model("anthropic", "claude-haiku-4-5", 1.00, 5.00),
        Model("anthropic", "claude-haiku-4-5-latest", 1.00, 5.00),
        # current Claude models think adaptively by default and take no temperature
        Model("anthropic", "claude-haiku-5-5", 0.10, 0.50, reasoning=True),
        Model("anthropic", "claude-sonnet-5-5", 2.00, 10.00, reasoning=True),
        Model("anthropic", "claude-opus-5-5", 4.00, 20.00, reasoning=True),
    )
}
DEFAULT_CHAIN: tuple[Model, ...] = (
    PRICES["gpt-6-luna"],
    PRICES["claude-haiku-5-5"],
    PRICES["gpt-5.4-nano"],
    PRICES["gpt-4.1-mini"],
    PRICES["gpt-4o-mini"],
    PRICES["claude-haiku-4-5"],
    PRICES["claude-haiku-3-5-20241022"],
)


def parse_chain(spec: str | None) -> tuple[Model, ...]:
    if not spec:
        return DEFAULT_CHAIN
    out: list[Model] = []
    for item in spec.split(","):
        provider, _, name = item.strip().partition(":")
        provider, name = provider.strip().lower(), name.strip()
        if provider not in ("openai", "anthropic") or not name:
            raise SystemExit(f"ICDCODER_MODELS: expected provider:model, got {item!r}")
        if name in PRICES:
            out.append(PRICES[name])
            continue
        dearest = max((m for m in PRICES.values() if m.provider == provider), key=lambda m: m.in_price + m.out_price)
        out.append(Model(provider, name, dearest.in_price, dearest.out_price, reasoning=reasoning_model(name)))
    return tuple(out) or DEFAULT_CHAIN


def reasoning_model(name: str) -> bool:
    """The GPT-5 and GPT-6 families reason before answering and keep the default
    temperature; older models take temperature 0."""
    return name.startswith(("gpt-5", "gpt-6"))


def estimate_tokens(text: str) -> int:
    """Rough token count that errs high: UTF-8 bytes over three."""
    return (len(text.encode("utf-8")) + 2) // 3


class LLMError(Exception):
    """A call that did not produce text.  ``kind`` says why."""

    def __init__(self, kind: str, detail: str = "", model: str = "") -> None:
        super().__init__(f"{kind}: {model} {detail}".strip(": "))
        self.kind = kind  # budget | auth | missing | rate | refused | timeout | transport | badreply
        self.detail = detail
        self.model = model


@dataclass(frozen=True)
class Reply:
    text: str
    in_tokens: int
    out_tokens: int
    cost: float
    model: str
    seconds: float


class Budget:
    """Running spend.  An estimate is reserved before each call and corrected
    afterwards with the usage the API reports.  Shared by the worker threads,
    so every change is made under a lock."""

    def __init__(self, limit_usd: float) -> None:
        self.limit = limit_usd
        self.spent = 0.0
        self.calls = 0
        self._lock = threading.Lock()

    def reserve(self, model: Model, in_tokens: int, out_tokens: int) -> float:
        cost = model.cost(in_tokens, out_tokens)
        with self._lock:
            if self.spent + cost > self.limit:
                raise LLMError("budget", f"${self.spent:.4f} spent, call needs about ${cost:.5f}", model.name)
            self.spent += cost
            self.calls += 1
        return cost

    def correct(self, reserved: float, actual: float) -> None:
        with self._lock:
            self.spent += actual - reserved


OPENAI_CHAT = "https://api.openai.com/v1/chat/completions"
OPENAI_MODELS = "https://api.openai.com/v1/models"
ANTHROPIC_MESSAGES = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODELS = "https://api.anthropic.com/v1/models"
OPENAI_EMBED = "https://api.openai.com/v1/embeddings"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMS = 256
EMBED_PRICE = 0.02  # USD per 1M input tokens

_TRANSIENT = ("rate", "timeout", "transport")


def env_proxies() -> dict[str, str]:
    """Proxies from the environment, either case, with an empty value meaning unset.

    urllib's own reading lets an empty lowercase ``https_proxy`` cancel a set
    ``HTTPS_PROXY``, and a compose file that passes both through gives exactly
    that pair when only the uppercase one is set (DECISIONS.md entry 23).
    """
    out: dict[str, str] = {}
    for scheme in ("https", "http"):
        for name in (f"{scheme}_proxy", f"{scheme.upper()}_PROXY"):
            value = os.environ.get(name, "").strip()
            if value:
                out.setdefault(scheme, value)
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Keep credentials and notes on the configured provider endpoint."""

    # Return the response to _request before urllib parses a Location or
    # constructs a new request carrying the original authentication headers.
    def http_error_302(self, req, fp, code, msg, headers):
        return fp

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class Client:
    def __init__(self, budget: Budget, timeout: float = 40.0, retries: int = 2) -> None:
        self.budget = budget
        self.deadline: float | None = None
        self.unavailable: frozenset[str] = frozenset()
        self._provider_lock = threading.Lock()
        self.timeout = timeout
        self.retries = retries
        # Proxies are read by env_proxies(), not by urllib (see there); NO_PROXY
        # is still honoured by ProxyHandler.  The SSL context honours
        # SSL_CERT_FILE / SSL_CERT_DIR.
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler(env_proxies()),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
            _NoRedirect(),
        )

    @staticmethod
    def has_key(provider: str) -> bool:
        # a few characters is a placeholder, not a key
        return len(os.environ.get("OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY", "")) >= 20

    # -- transport ----------------------------------------------------------------------

    def _remaining(self) -> float:
        if self.deadline is None:
            return self.timeout
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise LLMError("deadline")
        return min(left, self.timeout)

    def _request(self, method: str, url: str, headers: dict[str, str], body: dict | None = None) -> tuple[int, bytes]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            try:
                response = self.opener.open(req, timeout=self._remaining())
            except urllib.error.HTTPError as error:
                response = error
            with response:
                if 300 <= response.status < 400:
                    raise LLMError("redirect", f"HTTP {response.status}")
                return response.status, response.read()
        except (http.client.HTTPException, urllib.error.URLError, OSError) as e:
            kind = "timeout" if "timed out" in str(e).lower() or isinstance(e, (socket.timeout, TimeoutError)) else "transport"
            raise LLMError(kind, type(e).__name__) from None

    def _reserve(self, model: Model, inputs: int, outputs: int) -> float:
        # A spending refusal also applies to other calls on this provider,
        # including optional embeddings and second opinions.
        self._remaining()
        with self._provider_lock:
            if model.provider in self.unavailable:
                raise LLMError("refused")
            return self.budget.reserve(model, inputs, outputs)

    def disable(self, provider: str) -> None:
        with self._provider_lock:
            self.unavailable = self.unavailable | {provider}

    # -- calls ---------------------------------------------------------------------------

    def complete(
        self,
        model: Model,
        messages: list[dict[str, str]],
        max_tokens: int,
        system: str | None = None,
        effort: str = "low",
    ) -> Reply:
        """One completion.  Transient failures are retried; auth, budget and
        bad-request errors are not.  If the API rejects an optional parameter
        the request is retried once with the bare minimum.  ``effort`` is the
        reasoning effort for models that have one (gpt-6-luna takes none, low,
        medium, high, xhigh)."""
        in_est = estimate_tokens((system or "") + "".join(m["content"] for m in messages)) + 12 * (len(messages) + 2)
        bare = False
        attempt = 0
        cap = max_tokens
        while True:
            status = None
            reserved = self._reserve(model, in_est, cap)
            try:
                (status, raw), seconds = self._send(model, messages, cap, system, bare, effort)
                text, in_tok, out_tok = _parse(model.provider, status, raw)
            except LLMError as e:
                # A timeout or malformed success may have consumed the entire cap.
                if status is not None and 400 <= status < 500:
                    self.budget.correct(reserved, 0.0)
                if e.kind == "refused":
                    self.disable(model.provider)
                if e.kind == "truncated" and cap == max_tokens and cap > 0:
                    # A reasoning model may exhaust its cap before producing
                    # text. Allow just one larger reservation on explicit truncation.
                    cap *= 4
                    continue
                if e.kind == "badreply" and not bare:
                    bare = True
                    continue
                if e.kind not in _TRANSIENT or attempt >= self.retries:
                    raise
                attempt += 1
                time.sleep(1.5 * attempt)
                continue
            actual = model.cost(in_tok, out_tok) if in_tok is not None and out_tok is not None else reserved
            self.budget.correct(reserved, actual)
            return Reply(text, in_tok or 0, out_tok or 0, actual, model.name, seconds)

    def _send(
        self,
        model: Model,
        messages: list[dict[str, str]],
        max_tokens: int,
        system: str | None,
        bare: bool,
        effort: str,
    ) -> tuple[tuple[int, bytes], float]:
        t0 = time.monotonic()
        if model.provider == "openai":
            chat = [{"role": "system", "content": system}, *messages] if system else messages
            body: dict = {"model": model.name, "messages": chat, "max_completion_tokens": max_tokens}
            if not bare:
                if model.reasoning:
                    body["reasoning_effort"] = effort
                else:
                    body["temperature"] = 0
            headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        else:
            body = {"model": model.name, "max_tokens": max_tokens, "messages": messages}
            if not bare and not model.reasoning:
                body["temperature"] = 0
            if not bare and model.reasoning:
                # current Claude models take the effort in output_config; "none"
                # means no up-front thinking at the cheapest level
                if effort == "none":
                    body["thinking"] = {"type": "between_tools" if "sonnet" in model.name else "disabled"}
                body["output_config"] = {"effort": "low" if effort == "none" else effort}
            if system:
                body["system"] = system
            headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"
        url = OPENAI_CHAT if model.provider == "openai" else ANTHROPIC_MESSAGES
        return self._request("POST", url, headers, body), time.monotonic() - t0

    def embed(self, texts: list[str], model: str = EMBED_MODEL, dims: int = EMBED_DIMS) -> list[list[float]]:
        """OpenAI embeddings for ``texts``, costed like any other call.  Transient
        failures are retried; anything else raises LLMError."""
        m = Model("openai", model, EMBED_PRICE, 0.0)
        est = sum(estimate_tokens(t) for t in texts) + 8 * len(texts)
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"}
        body = {"model": model, "input": texts, "dimensions": dims}
        for attempt in range(self.retries + 1):
            reserved = self._reserve(m, est, 0)
            status, raw = self._request("POST", OPENAI_EMBED, headers, body)
            try:
                data = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                data = {}
            if status == 200:
                vectors = _vectors(data, len(texts), dims)
                usage = data.get("usage")
                used = usage.get("prompt_tokens") if isinstance(usage, dict) else None
                if type(used) is int and used > 0:
                    self.budget.correct(reserved, m.cost(used, 0))
                return vectors
            try:
                _parse("openai", status, raw)
                kind = "badreply"
            except LLMError as e:
                kind = e.kind
            if 400 <= status < 500:
                self.budget.correct(reserved, 0.0)
            if kind == "refused":
                self.disable(m.provider)
            if kind not in _TRANSIENT or attempt >= self.retries:
                raise LLMError(kind, f"embeddings HTTP {status}", model)
            time.sleep(1.5 * (attempt + 1))
        raise LLMError("transport", "embeddings retries exhausted", model)

    def list_models(self, provider: str) -> list[str]:
        """Model ids the key can reach.  Used by scripts only."""
        if provider == "openai":
            status, raw = self._request("GET", OPENAI_MODELS, {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
        else:
            status, raw = self._request(
                "GET", ANTHROPIC_MODELS, {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
            )
        _parse_usage_only(status, raw)
        return sorted(m["id"] for m in json.loads(raw)["data"])


def _vectors(data: dict, count: int, dims: int) -> list[list[float]]:
    try:
        rows = sorted(data["data"], key=lambda row: row["index"])
        if [r["index"] for r in rows] != list(range(count)):
            raise ValueError
        vectors = [r["embedding"] for r in rows]
        if all(isinstance(v, list) and len(v) == dims and all(math.isfinite(x) for x in v) for v in vectors):
            return vectors
    except (KeyError, ValueError, TypeError, OverflowError):
        raise LLMError("badreply", "invalid embedding data") from None
    raise LLMError("badreply", "invalid embedding dimensions or values")


def _parse_usage_only(status: int, raw: bytes) -> None:
    if status != 200:
        raise LLMError("auth" if status in (401, 403) else "badreply", f"HTTP {status}")


def _parse(provider: str, status: int, raw: bytes) -> tuple[str, int | None, int | None]:
    """Text and usage, or the most specific error we can name."""
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        data = {}
    if status != 200:
        if status in (401, 403):
            raise LLMError("auth", f"HTTP {status}")
        if status == 404:
            raise LLMError("missing", "HTTP 404")
        if status >= 500:
            raise LLMError("transport", f"HTTP {status}")
        # The proxy may use plain text or a nested provider error. Never
        # classify "rate limit exceeded" as exhaustion on "exceeded" alone.
        detail = raw[:2048].decode("utf-8", "replace").lower().replace("_", " ")
        spending = (
            "budget", "billing hard limit", "billing limit", "spend limit", "spending limit",
            "insufficient credit", "credit balance", "insufficient quota", "quota exceeded",
            "exceeded your current quota",
        )
        if status == 402 or any(marker in detail for marker in spending):
            raise LLMError("refused", f"HTTP {status}")
        if status == 429:
            raise LLMError("rate", "HTTP 429")
        raise LLMError("badreply", f"HTTP {status}")
    try:
        if provider == "openai":
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
            tokens = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
        else:
            text = "".join(p.get("text", "") for p in data["content"] if p.get("type") == "text")
            usage = data.get("usage", {})
            tokens = (usage.get("input_tokens"), usage.get("output_tokens"))
    except (KeyError, IndexError, TypeError, AttributeError):
        raise LLMError("badreply", "unexpected response shape") from None
    if not isinstance(text, str) or any(t is not None and (type(t) is not int or t < 0) for t in tokens):
        raise LLMError("badreply", "invalid content or usage")
    if not text.strip():
        reason = data["choices"][0].get("finish_reason") if provider == "openai" else data.get("stop_reason")
        if reason in ("length", "max_tokens"):
            raise LLMError("truncated", "output cap reached")
        raise LLMError("empty", "no text returned")
    return text, tokens[0], tokens[1]
