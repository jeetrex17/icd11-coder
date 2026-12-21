"""Transport invariants that also apply during provider discovery and retries."""
import http.client
import json
import time
from unittest import mock

from common import NoProxy
from icdcoder.llm import Budget, Client, LLMError, PRICES, _parse
from icdcoder.prompts import CODE_SYSTEM
from icdcoder.runner import probe


class TransportTests(NoProxy):
    def setUp(self):
        super().setUp()
        self.client = Client(Budget(0.05), retries=0)
        self.model = PRICES["gpt-6-luna"]
        self.messages = [{"role": "user", "content": "Consult note"}]

    def complete(self):
        return self.client.complete(self.model, self.messages, 200, system=CODE_SYSTEM)

    def test_both_openai_attempts_include_instructions_without_mutating_input(self):
        with mock.patch.object(self.client, "_request", return_value=(400, b"{}")) as request:
            with self.assertRaises(LLMError):
                self.complete()
        self.assertEqual(request.call_count, 2)
        self.assertEqual(len(self.messages), 1)
        for call in request.call_args_list:
            self.assertEqual(call.args[3]["messages"], [{"role": "system", "content": CODE_SYSTEM}, *self.messages])

    def test_truncated_http_response_is_a_transport_error(self):
        with mock.patch.object(self.client.opener, "open", side_effect=http.client.IncompleteRead(b"")):
            with self.assertRaises(LLMError) as caught:
                self.complete()
        self.assertEqual(caught.exception.kind, "transport")

    def test_expired_deadline_skips_calls_and_reservations(self):
        self.client.deadline = time.monotonic() - 1
        with mock.patch.object(self.client, "_request", return_value=(400, b"{}")) as request:
            for run in (self.complete, lambda: self.client.embed(["a"])):
                with self.assertRaises(LLMError) as caught:
                    run()
                self.assertEqual(caught.exception.kind, "deadline")
            request.assert_not_called()
        self.assertEqual(self.client.budget.calls, 0)

    def test_spent_key_is_skipped_for_later_models_and_repeat_probes(self):
        with mock.patch.object(self.client, "complete", side_effect=LLMError("refused")) as call:
            probe(self.client, (self.model, PRICES["gpt-4o-mini"]))
            probe(self.client, (self.model,))
        call.assert_called_once()

    def test_do_not_echo_provider_secrets(self):
        with self.assertRaises(LLMError) as caught:
            _parse("openai", 401, b'{"error":{"message":"bad token SECRET"}}')
        self.assertNotIn("SECRET", str(caught.exception))

    def test_invalid_content_and_usage_are_bad_replies(self):
        for content, usage in (([1], {}), ("text", []), ("text", {"prompt_tokens": -2})):
            data = {"choices": [{"message": {"content": content}}], "usage": usage}
            with self.subTest(data=data), self.assertRaises(LLMError):
                _parse("openai", 200, json.dumps(data).encode())

    def test_incomplete_usage_retains_reservation(self):
        data = b'{"choices":[{"message":{"content":"OK"}}],"usage":{"prompt_tokens":3}}'
        with mock.patch.object(self.client, "_request", return_value=(200, data)):
            self.assertGreater(self.complete().cost, 0)

    def test_malformed_success_still_counts_against_budget(self):
        with mock.patch.object(self.client, "_request", return_value=(200, b"{}")):
            with self.assertRaises(LLMError):
                self.complete()
        self.assertGreater(self.client.budget.spent, 0)

    def test_embedding_must_match_requested_dimensions(self):
        data = b'{"data":[{"index":0,"embedding":[1]}]}'
        with mock.patch.object(self.client, "_request", return_value=(200, data)):
            with self.assertRaises(LLMError):
                self.client.embed(["example"], dims=2)
