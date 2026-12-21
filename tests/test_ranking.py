import unittest
from common import build
from icdcoder.candidates import selection_outline
from icdcoder.coder import rank_choices


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, _, cls.local, _ = build()

    def test_only_promote_a_supported_specific_second_opinion_over_unspecified(self):
        for first, second, support, expected in (
            ("EA90.Z", "EA90.5", ["EA90.5"], "EA90.5"),
            ("EA90.Z", "CA07.0", ["CA07.0"], "EA90.Z"),
            ("EA90.Z", "EA90.5", [], "EA90.Z"),
            ("EA90.Z", "EA90.Y", ["EA90.Y"], "EA90.Z"),
            ("EA90.5", "EA90.0", ["EA90.0"], "EA90.5"),
        ):
            with self.subTest(first=first, second=second):
                result = rank_choices(self.mms, [first], second, support)
                self.assertEqual(result[0], expected)
                self.assertEqual(set(result[:2]), {first, second})
                self.assertEqual(len(result), len(set(result)))

    def test_two_sibling_choices_keep_the_default_as_insurance(self):
        self.assertEqual(rank_choices(self.mms, ["RA01.0", "RA01.1", "MG26"], None, []),
                         ["RA01.0", "RA01.1", "RA01"])
        self.assertEqual(rank_choices(self.mms, ["CA03.Z"], None, []), ["CA03.Z", "CA03.Y"])

    def test_real_selection_outline_has_promotions_but_omits_background(self):
        sem = ["5D46"]
        analysis = self.local.analyse("Dx: asthma. HTN stable on amlodipine.", promote=sem)
        text = selection_outline(self.mms, analysis, sem)
        self.assertNotIn("BA00 ", text)
        self.assertIn("5D46 ", text)
        self.assertLessEqual(len(text.splitlines()), 220)
