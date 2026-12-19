"""The code list and its hierarchy: the ground every other rule stands on."""
from __future__ import annotations

import json
import unittest

from common import MMS_PATH, build

from icdcoder.mms import normalize


def load_rows():
    with open(MMS_PATH, encoding="utf-8") as f:
        return json.load(f)




class TestHierarchy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows()
        cls.mms, _, _, _ = build()

    def test_the_derived_tree_agrees_with_the_leaf_flag_in_both_directions(self):
        # DECISIONS.md entry 2: my first analysis used dotted prefixes and this check caught it
        mismatches = [r["code"] for r in self.rows if bool(r.get("leaf")) != self.mms.is_leaf(normalize(r["code"]))]
        self.assertEqual(mismatches, [])
        self.assertEqual(len(self.mms), len(self.rows))

    def test_parent_is_the_code_minus_its_last_character(self):
        m = self.mms
        self.assertEqual(m.parent["CA23.30"], "CA23.3")
        self.assertEqual(m.parent["CA23.3"], "CA23")
        self.assertEqual(m.parent["1A03.0"], "1A03")
        self.assertNotIn("CA23", m.parent)  # a top-level code
        self.assertEqual(m.path("CA23.30"), ["CA23", "CA23.3", "CA23.30"])
        self.assertEqual(m.root("CA23.30"), "CA23")

    def test_residual_roots_have_no_parent(self):
        # "CA4Y Other specified lung infections" and "CA4Z ... unspecified" are separate roots
        self.assertNotIn("CA4Y", self.mms.parent)
        self.assertNotIn("CA4", self.mms.nodes)

    def test_normalize_mirrors_score_py(self):
        self.assertEqual(normalize(" NC72.2&XK8G "), "NC72.2")
        self.assertEqual(normalize("ca23.30/LB26.0"), "CA23.30")
        self.assertEqual(normalize(""), None)
        self.assertEqual(normalize(None), None)


class TestDefaultLeaf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, _, _, _ = build()

    def test_unspecified_child_first(self):
        self.assertEqual(self.mms.default_leaf("CA23"), "CA23.32")
        self.assertEqual(self.mms.default_leaf("FA01"), "FA01.Z")

    def test_a_child_whose_added_words_say_so(self):
        # "Gout without specification whether primary or secondary" is Gout with no further detail
        self.assertEqual(self.mms.default_leaf("FA25"), "FA25.2Z")

    def test_a_worded_unspecified_child_counts(self):
        # CA07.0 "Acute upper respiratory infection, site unspecified" has no Z in its code
        self.assertEqual(self.mms.default_leaf("CA07"), "CA07.0")

    def test_a_category_with_no_unspecified_child_is_its_own_answer(self):
        # DECISIONS.md entry 17; these were pushed down to an arbitrary child before
        for code in ("1B20.2", "5B81.0", "MA12", "ME24", "BD71", "RA01", "CB40"):
            with self.subTest(code=code):
                self.assertFalse(self.mms.is_leaf(code))
                self.assertEqual(self.mms.default_leaf(code), code)

    def test_other_specified_is_never_a_default(self):
        # the one exception: a family whose only residual child is titled "other and unspecified"
        odd = [c for c in self.mms.nodes if not self.mms.is_leaf(c) and self.mms.default_leaf(c).endswith("Y")]
        self.assertLessEqual(len(odd), 3)
        for c in odd:
            self.assertIn("unspecified", self.mms.nodes[self.mms.default_leaf(c)].title.lower(), c)
        self.assertIn("2E6A", odd)  # "Carcinoma in situ of other and unspecified part of the eye and adnexa"

    def test_a_type_plus_unspecified_site_is_not_the_unspecified_child(self):
        m = self.mms
        typed = [k for k in m.children["2B80.2"] if "site unspecified" in m.nodes[k].title and "Adenocarcinoma" in m.nodes[k].title]
        self.assertEqual(len(typed), 1)
        self.assertFalse(m.is_unspecified(typed[0]))
        self.assertEqual(m.default_leaf("2B80.2"), "2B80.2")

    def test_every_category_scores(self):
        # score.py accepts any category in the release, which is what makes the above valid
        valid = {normalize(r["code"]) for r in load_rows()}
        for code in ("1B20.2", "RA01", "MA12"):
            self.assertIn(code, valid)


if __name__ == "__main__":
    unittest.main()
