"""The run as a whole: every note answered whatever the model does, and a dead model path stops being tried."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path
from unittest import mock

from common import NoProxy, build, dev_notes, nosleep, read_jsonl

from icdcoder import __main__ as cli
from icdcoder import llm
from icdcoder.llm import Budget, Client, PRICES
from icdcoder.runner import Runner, probe
from fake_api import FakeAPI

MODEL = PRICES["gpt-6-luna"]


def contract(notes_path: Path, pred_path: Path, valid: set[str]) -> list[str]:
    """What score.py needs: every id once, at most three codes, every code a category.  Returns the problems."""
    want = [r["id"] for r in read_jsonl(notes_path)]
    seen: dict[str, list] = {}
    for r in read_jsonl(pred_path):
        seen.setdefault(r["id"], r["codes"])
    problems = [f"missing {i}" for i in want if i not in seen]
    problems += [f"{i}: {c}" for i, codes in seen.items() for c in codes if str(c).split("&")[0].split("/")[0].upper() not in valid]
    problems += [f"{i}: {len(codes)} codes" for i, codes in seen.items() if not 1 <= len(codes) <= 3]
    return problems


class TestCli(NoProxy):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.notes = self.tmp / "notes.jsonl"
        with open(self.notes, "w", encoding="utf-8") as f:
            for n in dev_notes()[:12]:
                f.write(json.dumps({"id": n["id"], "text": n["text"]}) + "\n")
            f.write(json.dumps({"id": "blank", "text": ""}) + "\n")  # an empty note still needs an answer
            f.write("\n\n")  # blank lines are skipped, like score.py does
        with open(cli.DEFAULT_MMS) as f:
            self.valid = {r["code"].upper() for r in json.load(f)}

    def run_cli(self, *args) -> int:
        out = self.tmp / "pred.jsonl"
        with contextlib.redirect_stderr(io.StringIO()):  # the CLI reports progress on stderr
            rc = cli.main([str(self.notes), str(out), *args])
        self.assertEqual(contract(self.notes, out, self.valid), [])
        return rc

    def test_no_key_answers_every_note_with_valid_codes(self):
        os.environ.pop("OPENAI_API_KEY")
        self.assertEqual(self.run_cli("--no-llm"), 0)
        self.assertEqual(self.run_cli(), 0)  # without --no-llm there is still no key: the lexical path stands

    def test_empty_text_and_unicode_survive(self):
        self.assertEqual(self.run_cli("--no-llm"), 0)

    def test_no_probe_if_local_pass_uses_up_the_deadline(self):
        with mock.patch.object(Client, "complete", side_effect=llm.LLMError("auth")) as call:
            self.run_cli("--time-limit", "0")
        call.assert_not_called()

    def test_fallback_is_complete_before_first_probe_and_probe_is_bounded(self):
        def check(client, model, *args, **kwargs):
            self.assertEqual(contract(self.notes, self.tmp / "pred.jsonl", self.valid), [])
            self.assertLessEqual(client.timeout, 10)
            self.assertEqual(client.retries, 0)
            self.assertLessEqual(client.deadline, start + 60)
            raise llm.LLMError("auth")

        start = time.monotonic()
        with mock.patch.object(Client, "complete", autospec=True, side_effect=check) as call:
            self.run_cli("--time-limit", "55", "--models", f"openai:{MODEL.name}")
        call.assert_called_once()

    def test_non_scalar_and_missing_ids_cannot_block_the_rest_of_the_file(self):
        self.notes.write_text('{}\n{"id": []}\n{"id": {}}\n{"id": null}\n{"id": 1}\n{"id": "1"}\n')
        self.assertEqual([n["id"] for n in cli.read_notes(self.notes)], [1, "1"])

    def test_a_damaged_input_file_does_not_stop_the_run(self):
        # a byte-order mark, a line that is not JSON, a line that is not an object, a repeated id,
        # a missing text, a text that is not a string, and bytes that are not UTF-8
        with open(self.notes, "wb") as f:
            f.write(b'\xef\xbb\xbf{"id": "a", "text": "Dx: acute tonsillitis"}\n')
            f.write(b'not json\n[1, 2]\n{"id": "a", "text": "again"}\n')
            f.write(b'{"id": "b"}\n{"id": "c", "text": null}\n{"id": 7, "text": 12}\n')
            f.write(b'{"id": "d", "text": "gout \xff\xfe left big toe"}\n')
        said: list[str] = []
        notes = cli.read_notes(self.notes, said.append)
        self.assertEqual([n["id"] for n in notes], ["a", "b", "c", 7, "d"])
        self.assertEqual(notes[0]["text"], "Dx: acute tonsillitis")
        self.assertIn("3 line(s) skipped", said[0])
        out = self.tmp / "damaged.jsonl"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main([str(self.notes), str(out), "--no-llm"]), 0)
        rows = read_jsonl(out)
        self.assertEqual([r["id"] for r in rows], ["a", "b", "c", 7, "d"])
        self.assertTrue(all(1 <= len(r["codes"]) <= 3 and all(c in self.valid for c in r["codes"]) for r in rows))

    def test_a_dead_model_path_still_answers_every_note(self):
        with mock.patch.object(llm, "OPENAI_CHAT", "http://127.0.0.1:9/v1/chat/completions"):
            with nosleep(), contextlib.redirect_stderr(io.StringIO()):
                rc = cli.main([str(self.notes), str(self.tmp / "pred2.jsonl"), "--budget", "0.05"])
        self.assertEqual(rc, 0)
        self.assertEqual(contract(self.notes, self.tmp / "pred2.jsonl", self.valid), [])

    def test_ledger_is_written_only_when_asked(self):
        ledger = self.tmp / "spend.jsonl"
        os.environ.pop("ICDCODER_LEDGER", None)
        self.run_cli("--no-llm")
        self.assertFalse(ledger.exists())
        with mock.patch.dict("os.environ", {"ICDCODER_LEDGER": str(ledger)}):
            os.environ["ICDCODER_LEDGER"] = str(ledger)
            self.run_cli("--no-llm")
            self.assertFalse(ledger.exists())
            api = FakeAPI().start()
            self.addCleanup(api.stop)
            with mock.patch.object(llm, "OPENAI_CHAT", api.url):
                self.notes.write_text('{"id":"1","text":"asthma"}\n')
                self.run_cli("--no-semantic", "--no-extract")
                api.mode = "auth"
                self.run_cli("--models", f"openai:{MODEL.name}")
        first, second = read_jsonl(ledger)
        self.assertEqual(first["calls"], 2)  # probe + single selection
        self.assertEqual(second["calls"], 1)  # probe only
        self.assertIsNone(second["model"])


class TestProbeAndRunner(NoProxy):
    def setUp(self):
        super().setUp()
        self.api = FakeAPI()
        self.api.start()
        self.addCleanup(self.api.stop)
        for patcher in (mock.patch.object(llm, "OPENAI_CHAT", self.api.url), nosleep()):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.mms, _, _, self.coder = build()
        self.notes = [{"id": n["id"], "text": n["text"]} for n in dev_notes()[:10]]

    def test_probe_picks_the_first_model_that_answers_and_skips_the_rest(self):
        client = Client(Budget(0.05), timeout=5)
        model, tried = probe(client, (MODEL, PRICES["gpt-4o-mini"]))
        self.assertIs(model, MODEL)
        self.assertEqual(len(self.api.requests), 1)
        self.assertTrue(any("ok in" in t for t in tried))

    def test_probe_with_a_refusing_endpoint_finds_no_model(self):
        self.api.mode = "refuse"
        model, tried = probe(Client(Budget(0.05), timeout=5), (MODEL, PRICES["gpt-4o-mini"]))
        self.assertIsNone(model)
        self.assertIn("refused", " ".join(tried))

    def test_errors_do_not_echo_provider_text_or_recompute_fallback(self):
        client = Client(Budget(0.05))
        error = llm.LLMError("auth", "sensitive echo")
        with mock.patch.object(client, "complete", side_effect=error):
            _, tried = probe(client, (MODEL,))
        self.assertNotIn(error.detail, str(tried))
        self.coder.attach_model(client, MODEL)
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(self.coder, "decide", side_effect=error):
            with mock.patch.object(self.coder.local, "predict", return_value=["CA23.32"]) as predict:
                summary = Runner(self.coder, Path(d) / "pred.jsonl", log=log).run(self.notes[:1])
            predict.assert_called_once()
            self.assertNotIn(error.detail, str(summary) + log.getvalue())
            self.assertEqual(summary["stopped"], "auth")

    def test_idle_polls_do_not_reset_the_failure_streak(self):
        def intermittent(pending, **kwargs):
            nonlocal idle
            idle = not idle
            if idle:
                return set(), pending
            done, remaining = wait(pending, return_when=FIRST_COMPLETED)
            first = done.pop()
            return {first}, remaining | done

        idle = False
        self.coder.attach_model(Client(Budget(0.05)), MODEL)
        with tempfile.TemporaryDirectory() as d, mock.patch("icdcoder.runner.wait", side_effect=intermittent):
            with mock.patch.object(self.coder, "decide", side_effect=RuntimeError("bad response")):
                summary = Runner(self.coder, Path(d) / "pred.jsonl", workers=1).run(self.notes)
            self.assertEqual(summary["stopped"], "8 failures in a row")

    def test_circuit_breaker_stops_after_eight_failures_in_a_row_and_every_note_is_still_answered(self):
        self.api.mode = "garbage"  # not fatal, so every note fails on its own
        # enough notes that the breaker, not the end of the input, stops the run
        self.notes = [{"id": n["id"], "text": n["text"]} for n in dev_notes()[:40]]
        client = Client(Budget(0.50), timeout=5, retries=0)
        self.coder.attach_model(client, MODEL)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "pred.jsonl"
            log = open(Path(d) / "log.jsonl", "w")
            s = Runner(self.coder, out, workers=2, time_limit=60, log=log).run(self.notes)
            log.close()
            self.assertEqual(s["upgraded"], 0)
            self.assertIsNotNone(s["stopped"])
            self.assertIn("failures in a row", s["stopped"])
            rows = read_jsonl(out)
            ids = [r["id"] for r in rows]
            self.assertEqual(ids, [n["id"] for n in self.notes])  # in input order, none missing
            codes = [r["codes"] for r in rows]
            self.assertTrue(all(1 <= len(c) <= 3 and all(x in self.mms for x in c) for c in codes))
            # four calls per failing note without the breaker (two stages, each retried bare);
            # it trips after eight, and at most four more notes are already in flight
            self.assertLessEqual(s["calls"], 4 * (8 + 4))
            self.assertGreaterEqual(s["calls"], 8)

    def test_empty_slots_are_filled_with_the_residual_twin_and_the_next_picks(self):
        self.api.reply = '{"codes": ["8E22.Z"], "why": "test"}'
        self.coder.attach_model(Client(Budget(0.50), timeout=5), MODEL)
        d = self.coder.decide(self.notes[0]["text"])
        self.assertEqual(d.codes[0], "8E22.Z")  # the model's answer stays first
        self.assertIn("8E22.Y", d.codes)
        self.assertEqual(len(d.codes), 3)
        self.assertEqual(len(set(d.codes)), 3)

    def test_second_opinion_requires_support_to_displace_unspecified(self):
        self.addCleanup(setattr, self.coder, "second", None)
        self.api.reply = '{"codes": ["8E22.Z"], "why": "first"}'
        self.api.by_model = {"gpt-4o-mini": '{"codes": ["CA23.32", "8E22.Z"], "why": "second"}'}
        self.coder.attach_model(Client(Budget(0.50), timeout=5), MODEL)
        self.coder.second, self.coder.second_spent = PRICES["gpt-4o-mini"], 0.0
        for diagnosis, expected in (
            ("gout", ["8E22.Z", "CA23.32", "8E22.Y"]),
            ("asthma", ["CA23.32", "8E22.Z", "8E22.Y"]),
        ):
            with self.subTest(diagnosis=diagnosis):
                self.api.extract_reply = json.dumps({**json.loads(self.api.extract_reply), "diagnosis": [diagnosis]})
                decision = self.coder.decide(f"Dx: {diagnosis}.")
                self.assertEqual(decision.codes, expected)
                self.assertEqual(decision.second, "CA23.32")
        self.assertGreater(self.coder.second_spent, 0)

    def test_a_second_opinion_that_agrees_fails_or_is_out_of_allowance_changes_nothing(self):
        self.addCleanup(setattr, self.coder, "second", None)
        self.api.reply = '{"codes": ["8E22.Z"], "why": "first"}'
        self.coder.attach_model(Client(Budget(0.50), timeout=5), MODEL)
        plain = self.coder.decide(self.notes[0]["text"]).codes
        self.coder.second, self.coder.second_spent = PRICES["gpt-4o-mini"], 0.0
        self.assertEqual(self.coder.decide(self.notes[0]["text"]).codes, plain)  # it agrees
        self.api.by_model = {"gpt-4o-mini": "not json at all"}
        self.assertEqual(self.coder.decide(self.notes[0]["text"]).codes, plain)  # it fails
        self.api.by_model = {"gpt-4o-mini": '{"codes": ["CA23.32"]}'}
        self.coder.second_spent = self.coder.second_allowance
        n = len(self.api.requests)
        self.assertEqual(self.coder.decide(self.notes[0]["text"]).codes, plain)  # nothing left for it
        self.assertEqual(len(self.api.requests) - n, 2)  # extraction and selection only
        self.coder.second_spent, self.coder.notes_left = 0.0, 300  # 300 notes to go need more than is left
        self.addCleanup(setattr, self.coder, "notes_left", 0)
        n = len(self.api.requests)
        self.assertEqual(self.coder.decide(self.notes[0]["text"]).codes, plain)
        self.assertEqual(len(self.api.requests) - n, 2)

    def test_model_answers_replace_the_lexical_ones_and_cost_is_counted(self):
        client = Client(Budget(0.50), timeout=5)
        self.coder.attach_model(client, MODEL)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "pred.jsonl"
            s = Runner(self.coder, out, workers=2, time_limit=60).run(self.notes)
            self.assertEqual(s["upgraded"], len(self.notes))
            self.assertGreater(s["usd"], 0)
            self.assertEqual(len(self.api.requests), 2 * len(self.notes))  # extraction and selection per note
            self.assertIsNone(s["stopped"])


if __name__ == "__main__":
    unittest.main()
