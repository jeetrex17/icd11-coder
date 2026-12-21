"""Check the release importer against wrapped lines in the shipped WHO data."""
import unittest
from common import ROOT, read_jsonl
from scripts.build_who_data import inclusion_terms


class InclusionTests(unittest.TestCase):
    def test_only_join_if_the_definition_proves_the_break(self):
        self.assertEqual(inclusion_terms(["clinical", "term"], "Clinical term"), ["clinical term"])
        self.assertEqual(inclusion_terms(["red", "blue"], "red or blue"), ["red", "blue"])

    def test_no_wrapped_inclusion_is_indexed_as_separate_terms(self):
        for row in read_jsonl(ROOT / "data/who_text.jsonl"):
            parts = row["inclusions"]
            self.assertEqual(parts, inclusion_terms(parts, row["definition"]), row["code"])
        aliases = read_jsonl(ROOT / "data/aliases/who.jsonl")
        self.assertFalse(any(r["alias"] in ("pressure", "confirmation") for r in aliases))
