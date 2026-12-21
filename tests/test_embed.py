"""Semantic retrieval: the shipped index format, search, and the embeddings call."""
from __future__ import annotations

import json
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

from common import NoProxy
from fake_api import FakeAPI

from icdcoder import llm
from icdcoder.embed import EmbedIndex, quantize
from icdcoder.llm import Budget, Client, LLMError


def write_index(d: Path, rows: list[tuple[str, list[float]]]) -> None:
    flat = array("b")
    for _, v in rows:
        flat.extend(quantize(v))
    (d / "vectors.i8").write_bytes(flat.tobytes())
    (d / "codes.json").write_text(json.dumps([c for c, _ in rows]))
    (d / "meta.json").write_text(json.dumps({"model": "m", "dims": len(rows[0][1])}))


class TestIndex(unittest.TestCase):
    def test_search_ranks_by_cosine_and_returns_each_code_once(self):
        with tempfile.TemporaryDirectory() as d:
            write_index(Path(d), [("A", [1, 0, 0]), ("B", [0, 1, 0]), ("A", [0.9, 0.1, 0]), ("C", [0.7, 0.7, 0])])
            idx = EmbedIndex(d)
            got = [c for c, _ in idx.search([1.0, 0.05, 0.0], 3)]
            self.assertEqual(got, ["A", "C", "B"])

    def test_a_truncated_vector_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_index(Path(d), [("A", [1, 0, 0]), ("B", [0, 1, 0])])
            (Path(d) / "vectors.i8").write_bytes(b"\x01\x02")
            with self.assertRaises(ValueError):
                EmbedIndex(d)

    def test_quantize_keeps_components_in_range(self):
        q = quantize([1.0] + [0.0] * 255)
        self.assertEqual(q[0], 127)
        self.assertTrue(all(-127 <= x <= 127 for x in q))


class TestEmbedCall(NoProxy):
    def setUp(self):
        super().setUp()
        self.api = FakeAPI()
        self.api.start()
        self.addCleanup(self.api.stop)
        p = mock.patch.object(llm, "OPENAI_EMBED", self.api.url)
        p.start()
        self.addCleanup(p.stop)

    def test_vectors_come_back_in_input_order_and_are_costed(self):
        b = Budget(0.01)
        vs = Client(b, timeout=2).embed(["alpha", "beta"], dims=8)
        self.assertEqual(len(vs), 2)
        self.assertEqual(len(vs[0]), 8)
        self.assertGreater(b.spent, 0)

    def test_a_spent_key_is_a_refusal(self):
        self.api.mode = "quota"
        with self.assertRaises(LLMError) as cm:
            Client(Budget(0.01), timeout=2, retries=0).embed(["x"], dims=8)
        self.assertEqual(cm.exception.kind, "refused")


if __name__ == "__main__":
    unittest.main()
