"""Regressions for inputs that either stopped a batch or changed the diagnosis."""

from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import build, read_jsonl
from icdcoder.patient import read_patient
from icdcoder.runner import Runner
from icdcoder.text import read_note


class SafetyTests(unittest.TestCase):
    def test_spelled_ages_match_entire_numbers(self):
        for words, years in (
            ("eighteen years old", 18),
            ("sixteen months", 16 / 12),
            ("sixty years old", 60),
            ("eighty years old", 80),
        ):
            with self.subTest(words=words):
                self.assertAlmostEqual(
                    read_patient("The patient is " + words).age_years, years
                )

    def test_unknown_spelling_cannot_crash_age_lookup(self):
        self.assertIsNone(read_patient("She is SİX years old.").age_years)

    def test_isolate_and_count_local_failure_without_leaking_details(self):
        _, _, local, coder = build()
        notes = [{"id": i, "text": "Dx: asthma."} for i in range(3)]
        log = StringIO()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.jsonl"
            answers = [["CA23.32"], ValueError("private information"), ["CA23.32"]]
            with patch.object(local, "predict", side_effect=answers):
                summary = Runner(coder, path, log=log).run(notes)
            rows = read_jsonl(path)
        self.assertEqual([r["id"] for r in rows], [0, 1, 2])
        self.assertEqual(
            [r["codes"] for r in rows], [["CA23.32"], [local.fallback], ["CA23.32"]]
        )
        self.assertEqual(summary["local_errors"], 1)
        self.assertEqual(summary["unspecified_contact"], 1)
        self.assertIn("ValueError", log.getvalue())
        self.assertNotIn("private information", log.getvalue() + str(summary))

    def test_exclusion_in_both_directions_and_later_confirmation(self):
        _, _, local, _ = build()
        for statement in (
            "acute otitis media ruled out",
            "ruled out acute otitis media",
            "acute otitis media was ruled out",
            "we ruled out acute otitis media",
            "tests ruled out acute otitis media",
            "exam has ruled out acute otitis media",
        ):
            with self.subTest(statement=statement):
                note = f"Asthma. Dx: {statement}."
                self.assertNotIn("otitis", read_note(note).query)
                self.assertEqual(local.predict(note)[0], "CA23.32")
        self.assertIn(
            "asthma", read_note("Pneumonia ruled out but asthma confirmed.").query
        )
        self.assertIn(
            "asthma", read_note("Asthma ruled out last month. Dx: asthma.").query
        )

    def test_uncertainty_cannot_displace_a_confirmed_diagnosis(self):
        _, _, local, _ = build()
        self.assertEqual(
            local.predict(
                "Asthma confirmed. Dx: acute otitis media cannot be ruled out."
            )[0],
            "CA23.32",
        )

    def test_unresolved_is_weaker_than_confirmed_and_not_excluded(self):
        for statement in (
            "pneumonia not ruled out",
            "pneumonia cannot be ruled out",
            "pneumonia has not yet been ruled out",
        ):
            with self.subTest(statement=statement):
                weight = read_note(statement).query["pneumonia"]
                self.assertGreater(weight, 0)
                self.assertLess(
                    weight, read_note("Pneumonia confirmed").query["pneumonia"]
                )

    def test_instrument_exclusions(self):
        for test in ("ECG", "EKG", "MRI", "CT", "CXR", "Ultrasound"):
            note = f"Asthma. {test} ruled out ventricular tachycardia."
            self.assertNotIn("tachycardia", read_note(note).query)
            self.assertEqual(build()[2].predict(note)[0], "CA23.32")
