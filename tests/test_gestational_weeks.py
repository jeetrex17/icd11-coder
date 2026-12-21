"""A numerical age is not evidence of weeks of gestation."""

import unittest

from common import build


class TestGestationalWeeks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, _, cls.local, _ = build()

    def test_age_without_diagnosis(self):
        for note in ("miaka 35", "Mama wa miaka 35.", "32 yaşında kadın.", "miaka 50", "35", "miaka 37"):
            with self.subTest(note=note):
                self.assertEqual(self.local.predict(note), ["QF4Z"])

    def test_no_newborn_alternative_from_an_age(self):
        for note in ("Woman aged 35.", "miaka 33. Review in 2 weeks.", "Mama wa miaka 35. Utambuzi ni nimonia."):
            with self.subTest(note=note):
                self.assertFalse(any(c.startswith("KA21.") for c in self.local.predict(note)))
        self.assertEqual(self.local.predict("Mama wa miaka 35. Utambuzi ni nimonia.")[0], "CA40.Z")

    def test_week_count_belongs_to_the_number(self):
        for detail in ("32 weeks", "32wk", "32/40", "gestation: 32", "born at 32", "preterm at 32"):
            with self.subTest(detail=detail):
                hits = self.local.analyse(f"Mother aged 35. Preterm newborn, {detail}.").hits
                self.assertIn("KA21.44", hits)
                self.assertNotIn("KA21.47", hits)
        for detail in ("35 years old", "35-year-old", "35 days old", "35 y/o"):
            with self.subTest(detail=detail):
                self.assertNotIn("KA21.47", self.local.analyse(f"Preterm {detail}.").hits)

        self.assertNotIn("KA21.47", self.local.analyse("Woman aged 35 preterm delivery.").hits)

    def test_week_thresholds_and_alias(self):
        self.assertNotIn("JA60.2", self.local.analyse("miaka 22").hits)
        self.assertEqual(self.local.predict("Late vomiting of pregnancy.")[0], "JA60.2")
        self.assertIn("JA8D.0", self.local.analyse("False labour at 34 weeks.").hits)
        self.assertIn("JA8D.1", self.local.analyse("False labour at 39 weeks.").hits)
        self.assertIn("KA21.30", self.local.analyse("Extreme prematurity, born at 21 weeks.").hits)

    def test_explicit_upper_bound_is_not_a_completed_count(self):
        for code in ("KA21.30", "JA8D.0"):
            with self.subTest(code=code):
                self.assertEqual(self.local.predict(self.mms.nodes[code].title)[0], code)

    def test_partial_weeks(self):
        for duration in ("35+4 weeks", "35 4/7 weeks", "35w4d"):
            with self.subTest(duration=duration):
                note = f"Preterm baby delivered at {duration} gestation, now 2 days old."
                self.assertEqual(self.local.predict(note)[0], "KA21.47")

    def test_dose_cannot_supply_newborn_weight(self):
        for note in ("Tablet 500 mg", "Dose 1000 mg", "Tablet 1500 mg"):
            with self.subTest(note=note):
                self.assertFalse(any(c.startswith("KA21.") for c in self.local.predict(note)))
        self.assertNotIn("KA21.01", self.local.predict("Tablet 500 mg. Baby."))
        self.assertEqual(self.local.predict("Newborn 500-749 g.")[0], "KA21.01")

    def test_preterm_newborn(self):
        note = "Preterm baby born at 35 weeks gestation, now 2 days old"
        self.assertEqual(self.local.predict(note), ["KA21.47", "KA21.4Z", "JB00.Z"])
        self.assertEqual(self.local.predict("Preterm newborn.")[0], "KA21.4Z")
