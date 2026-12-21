"""Shared fixtures for the tests: the release, the index and the coder, built once."""
from __future__ import annotations

import json
import os
import sys
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icdcoder import Coder, CodeIndex, LocalCoder, MMS  # noqa: E402
from icdcoder.aliases import load_aliases  # noqa: E402
from icdcoder.coder import load_conventions  # noqa: E402

MMS_PATH = ROOT / "public/data/mms-2026-01.json"
_built: tuple[MMS, CodeIndex, LocalCoder, Coder] | None = None


def build() -> tuple[MMS, CodeIndex, LocalCoder, Coder]:
    """The release, the index, the lexical coder and the two-stage coder (offline)."""
    global _built
    if _built is None:
        mms = MMS.load(MMS_PATH)
        index = CodeIndex(mms, load_aliases(sorted((ROOT / "data/aliases").glob("*.jsonl"))))
        local = LocalCoder(mms, index)
        _built = (mms, index, local, Coder(mms, local, load_conventions(ROOT / "data/conventions.jsonl")))
    return _built


def nosleep():
    """A patcher that removes the client's retry pauses without touching time.sleep for the fake server too."""
    import time as _time
    from types import SimpleNamespace

    from icdcoder import llm
    fake = SimpleNamespace(monotonic=_time.monotonic, strftime=_time.strftime, sleep=lambda s: None)
    return unittest.mock.patch.object(llm, "time", fake)


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dev_notes() -> list[dict]:
    """Synthetic inputs for runner tests, independent of the private dev set."""
    examples = ("Dx: asthma.", "No fever. Dx: acute tonsillitis.", "Diagnóstico: migraña con aura.", "Dx: gout.")
    return [{"id": f"sample-{i}", "text": examples[i % len(examples)]} for i in range(40)]


class NoProxy(unittest.TestCase):
    """The fake API is on localhost: no proxy variables may get in the way, and no real key may be used."""

    def setUp(self) -> None:
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for var in ("ANTHROPIC_API_KEY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(var, None)
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        os.environ["OPENAI_API_KEY"] = "sk-" + "x" * 30  # a placeholder long enough to count as a key
