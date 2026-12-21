"""Offline regression checks for partial output and failure costs."""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from common import NoProxy, build, nosleep, read_jsonl
from icdcoder.coder import Coder
from icdcoder.llm import Budget, Client, LLMError, PRICES
from icdcoder.runner import Runner


MODEL = PRICES["gpt-6-luna"]
MESSAGES = [{"role": "user", "content": "hello"}]


class RuntimeTests(NoProxy):
    def setUp(self):
        super().setUp()
        skip = nosleep()
        skip.start()
        self.addCleanup(skip.stop)
        self.client = Client(Budget(0.70))

    def test_repeated_empty_text_cannot_grow_output_cap_without_bound(self):
        for reason, caps in (("length", [2000, 8000]), ("stop", [2000])):
            data = {"choices": [{"message": {"content": ""}, "finish_reason": reason}]}
            with (
                self.subTest(reason=reason),
                patch.object(
                    self.client,
                    "_request",
                    return_value=(200, json.dumps(data).encode()),
                ) as send,
            ):
                with self.assertRaises(LLMError):
                    self.client.complete(MODEL, MESSAGES, 2000)
                self.assertEqual(
                    [c.args[3]["max_completion_tokens"] for c in send.call_args_list],
                    caps,
                )
        self.assertGreater(self.client.budget.spent, 0)
        self.assertLess(self.client.budget.spent, 0.01)

    def test_textual_budget_refusal_blocks_chat_and_embeddings_for_same_provider(self):
        for body in (
            b'{"error":{"message":"Budget exceeded"}}',
            b"spend limit reached",
            b'{"error":{"type":"quota_exceeded"}}',
            b'{"message":"insufficient credits"}',
            b'{"error":{"code":"budget_exhausted"}}',
        ):
            for embed_first in (False, True):
                client = Client(Budget(0.70))
                calls = [
                    lambda: client.complete(MODEL, MESSAGES, 500),
                    lambda: client.embed(["x"]),
                ]
                with (
                    self.subTest(body=body, embed_first=embed_first),
                    patch.object(client, "_request", return_value=(429, body)) as send,
                ):
                    for call in reversed(calls) if embed_first else calls:
                        with self.assertRaises(LLMError) as raised:
                            call()
                        self.assertEqual(raised.exception.kind, "refused")
                    self.assertEqual(send.call_count, 1)
                    self.assertEqual(client.budget.spent, 0)
                    self.assertNotIn("anthropic", client.unavailable)

    def test_transient_rate_exceeded_is_still_retried(self):
        outcomes = [
            (429, b'{"error":{"message":"Rate limit exceeded, see billing dashboard"}}'),
            (200, b'{"choices":[{"message":{"content":"ok"}}]}'),
        ]
        with patch.object(self.client, "_request", side_effect=outcomes) as send:
            self.assertEqual(self.client.complete(MODEL, MESSAGES, 500).text, "ok")
            self.assertEqual(send.call_count, 2)

    def test_local_output_exists_even_if_interrupted_mid_pass(self):
        coder = Mock(online=False)
        coder.valid.side_effect = lambda codes: codes
        coder.local.predict.side_effect = [["CA23.32"], KeyboardInterrupt]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "result.jsonl"
            with self.assertRaises(KeyboardInterrupt):
                Runner(coder, out).run([{"id": i, "text": "test"} for i in range(2)])
            self.assertTrue(out.exists())
            self.assertEqual(read_jsonl(out), [{"id": 0, "codes": ["CA23.32"]}])

    def test_stop_before_another_stage_when_extraction_exhausts_transport(self):
        mms, _, local, _ = build()
        coder = Coder(mms, local)
        coder.attach_model(self.client, MODEL)
        notes = [{"id": i, "text": "Dx: asthma."} for i in range(20)]
        for kind in ("timeout", "empty", "refused"):
            with (
                self.subTest(kind=kind),
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    self.client, "complete", side_effect=LLMError(kind)
                ) as send,
            ):
                out = Path(directory) / "result.jsonl"
                result = Runner(coder, out, workers=1).run(notes)
                self.assertEqual(result["upgraded"], 0)
                self.assertEqual(len(read_jsonl(out)), len(notes))
                self.assertLessEqual(send.call_count, 1 if kind == "refused" else 10)
