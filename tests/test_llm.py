"""The model client against a fake endpoint: every way the graded run can go wrong."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from common import NoProxy, nosleep
from fake_api import FakeAPI

from icdcoder import llm
from icdcoder.llm import Budget, Client, LLMError, PRICES

MODEL = PRICES["gpt-6-luna"]
MSG = [{"role": "user", "content": "Code this note."}]


class ClientCases(NoProxy):
    def setUp(self) -> None:
        super().setUp()
        self.api = self.fake_cls(reply=self.REPLY)
        self.api.start()
        self.addCleanup(self.api.stop)
        patcher = mock.patch.object(llm, "OPENAI_CHAT", self.api.url)
        patcher.start()
        self.addCleanup(patcher.stop)
        sleeper = nosleep()  # retries wait 1.5 s each
        sleeper.start()
        self.addCleanup(sleeper.stop)
        self.budget = Budget(0.10)
        self.client = Client(self.budget, timeout=1.0)

    fake_cls = FakeAPI
    REPLY = '{"codes": ["CA23.32"]}'

    def call(self, **kw):
        return self.client.complete(MODEL, MSG, kw.pop("max_tokens", 2000), **kw)


class TestBudget(ClientCases):
    def test_a_call_that_would_pass_the_limit_is_refused_before_it_is_made(self):
        self.budget.limit = 0.000001
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "budget")
        self.assertEqual(self.api.requests, [])  # the endpoint was never asked

    def test_spend_is_the_api_reported_figure_not_the_estimate(self):
        r = self.call()
        self.assertAlmostEqual(self.budget.spent, MODEL.cost(self.api.in_tokens, self.api.out_tokens), places=10)
        self.assertAlmostEqual(r.cost, self.budget.spent, places=10)
        self.assertLess(self.budget.spent, MODEL.cost(2000, 2000))  # the reservation was higher than the truth

    def test_estimate_errs_high_for_non_english_text(self):
        # three bytes per character for Devanagari, so the estimate is never low
        self.assertGreaterEqual(llm.estimate_tokens("मरीज़ को बुखार है"), 5)


class TestFailures(ClientCases):
    def test_budget_refused_402_is_not_retried(self):
        self.api.mode = "refuse"
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "refused")
        self.assertEqual(len(self.api.requests), 1)

    def test_spend_limit_429_is_a_refusal_not_a_rate_limit(self):
        self.api.mode = "quota"
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "refused")
        self.assertEqual(len(self.api.requests), 1)  # not retried

    def test_bad_key_and_missing_model_are_fatal(self):
        self.api.mode = "auth"
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "auth")
        self.api.mode = "missing"
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "missing")
        self.assertEqual(len(self.api.requests), 2)

    def test_rate_limit_is_retried_and_then_succeeds(self):
        self.api.mode = "rate"
        r = self.call()
        self.assertEqual(r.text, self.REPLY)
        self.assertEqual(len(self.api.requests), 2)

    def test_timeout_is_retried_then_reported(self):
        self.api.mode = "slow"
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "timeout")
        self.assertEqual(len(self.api.requests), 1 + self.client.retries)

    def test_unreachable_endpoint_is_transport_not_a_crash(self):
        self.api.mode = "ok"
        with mock.patch.object(llm, "OPENAI_CHAT", "http://127.0.0.1:9/v1/chat/completions"):
            with self.assertRaises(LLMError) as cm:
                self.client = Client(Budget(0.10), timeout=1.0, retries=0)
                self.call()
        self.assertEqual(cm.exception.kind, "transport")

    def test_garbage_reply_is_retried_without_optional_parameters_then_reported(self):
        self.api.mode = "garbage"
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "badreply")
        self.assertEqual(len(self.api.requests), 2)
        self.assertIn("reasoning_effort", self.api.requests[0])
        self.assertNotIn("reasoning_effort", self.api.requests[1])  # the bare retry
        self.assertNotIn("temperature", self.api.requests[1])

    def test_wrong_shape_is_a_bad_reply(self):
        self.api.mode = "shape"
        with self.assertRaises(LLMError) as cm:
            self.call()
        self.assertEqual(cm.exception.kind, "badreply")

    def test_empty_reply_comes_back_with_four_times_the_room(self):
        # a reasoning model that spent the whole cap thinking (DECISIONS.md entry 13)
        self.api.mode = "empty"
        r = self.call(max_tokens=500)
        self.assertEqual(r.text, self.REPLY)
        self.assertEqual(len(self.api.requests), 2)
        self.assertEqual(self.api.requests[0]["max_completion_tokens"], 500)
        self.assertEqual(self.api.requests[1]["max_completion_tokens"], 2000)

    def test_timeouts_still_count_against_the_budget(self):
        self.api.mode = "slow"
        before = self.budget.spent
        with self.assertRaises(LLMError):
            self.call()
        self.assertGreater(self.budget.spent, before)  # never assume a timeout was free


class TestKeyAndChain(NoProxy):
    def test_a_placeholder_is_not_a_key(self):
        os.environ["OPENAI_API_KEY"] = "sk-abc"
        self.assertFalse(Client.has_key("openai"))
        os.environ["OPENAI_API_KEY"] = "sk-" + "x" * 30
        self.assertTrue(Client.has_key("openai"))
        os.environ.pop("OPENAI_API_KEY")
        self.assertFalse(Client.has_key("openai"))

    def test_an_unknown_model_is_costed_at_the_dearest_price(self):
        (m,) = llm.parse_chain("openai:gpt-7-omega")
        self.assertEqual(m.cost(1e6, 0), max(x.in_price for x in PRICES.values() if x.provider == "openai"))
        self.assertFalse(m.reasoning)
        self.assertTrue(llm.parse_chain("openai:gpt-6-luna")[0].reasoning)

    def test_chain_default_is_cheapest_first(self):
        names = [m.name for m in llm.parse_chain(None)]
        self.assertEqual(names[0], "gpt-6-luna")
        with self.assertRaises(SystemExit):
            llm.parse_chain("openai")



class TestProxyEnvironment(unittest.TestCase):
    """The grader passes HTTPS_PROXY; compose may add an empty https_proxy beside it."""

    def proxies(self, **env):
        names = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
        with mock.patch.dict(os.environ, {n: "" for n in names}):
            for n in names:
                del os.environ[n]
            os.environ.update(env)
            return llm.env_proxies()

    def test_an_empty_lowercase_variable_does_not_cancel_the_uppercase_one(self):
        self.assertEqual(self.proxies(HTTPS_PROXY="http://proxy:3128", https_proxy="")["https"], "http://proxy:3128")

    def test_either_case_works_alone(self):
        self.assertEqual(self.proxies(https_proxy="http://p:1")["https"], "http://p:1")
        self.assertEqual(self.proxies(HTTPS_PROXY="http://p:2")["https"], "http://p:2")

    def test_nothing_set_means_no_proxy(self):
        self.assertEqual(self.proxies(HTTPS_PROXY="", https_proxy=" "), {})



class TestClaudeRequest(NoProxy):
    def body(self, name: str, effort: str) -> dict:
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-" + "x" * 30
        client = Client(Budget(0.05))
        seen = {}
        with mock.patch.object(client, "_request", lambda method, url, headers, body=None: seen.update(body=body) or (200, b"{}")):
            client._send(PRICES[name], [{"role": "user", "content": "hi"}], 100, None, False, effort)
        return seen["body"]

    def test_effort_reaches_a_current_claude_model(self):
        b = self.body("claude-haiku-5-5", "high")
        self.assertEqual(b["output_config"], {"effort": "high"})
        self.assertNotIn("temperature", b)
        self.assertNotIn("thinking", b)

    def test_none_turns_thinking_off_at_the_lowest_effort(self):
        b = self.body("claude-haiku-5-5", "none")
        self.assertEqual((b["thinking"], b["output_config"]), ({"type": "disabled"}, {"effort": "low"}))

    def test_an_older_claude_model_gets_temperature_and_no_effort(self):
        b = self.body("claude-haiku-4-5", "high")
        self.assertEqual(b["temperature"], 0)
        self.assertNotIn("output_config", b)


if __name__ == "__main__":
    unittest.main()
