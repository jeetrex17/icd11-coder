"""Regression pairs for evidence lost or invented by the local fallback."""

import unittest

from common import build
from icdcoder.qualifiers import refine
from icdcoder.text import read_note


class TestEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, _, cls.local, _ = build()

    def test_short_function_words_do_not_establish_a_diagnosis(self):
        for note in (
            "al",
            "na",
            "de",
            "la",
            "el",
            "et",
            "le",
            "del",
            "para",
            "de la",
            "le et la",
        ):
            with self.subTest(note=note):
                self.assertEqual(self.local.predict(note), ["QF4Z"])

    def test_medical_names_retain_short_words(self):
        for name, code in (
            ("AL amyloidosis", "5D00.0"),
            ("low Na", "5C72"),
            ("de Quervain thyroiditis", "5A03.1"),
            ("La Crosse encephalitis", "1C8D"),
            ("Le Fort fracture type II", "NA02.41"),
            ("Para ovarian cyst", "GA18.4"),
            ("Para-central scotoma", "9D42.5"),
            ("Myelodysplastic syndrome with isolated del(5q)", "2A36"),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.local.predict(name)[0], code)

    def test_dismissed_differential_cannot_win(self):
        text = "Differential appendicitis vs gastroenteritis. Final impression: acute gastroenteritis, appendicitis unlikely."
        self.assertEqual(self.local.predict(text)[0], "1A40.Z")
        self.assertNotIn("appendicitis", read_note("Appendicitis is unlikely.").query)
        self.assertIn(
            "appendicitis",
            read_note("Dx: appendicitis but perforation unlikely.").query,
        )
        self.assertIn("appendicitis", read_note("Appendicitis not unlikely.").query)
        self.assertIn(
            "appendicitis", read_note("Appendicitis unlikely to recur.").query
        )
        self.assertIn(
            "appendicitis",
            read_note("Appendicitis unlikely. Later confirmed appendicitis.").query,
        )

    def test_unlikely_scope_preserves_adjacent_diagnosis(self):
        for text, keep, drop in (
            (
                "Dx: appendicitis with perforation unlikely.",
                "appendicitis",
                "perforation",
            ),
            ("Dx: pneumonia and tuberculosis unlikely.", "pneumonia", "tuberculosis"),
        ):
            with self.subTest(text=text):
                query = read_note(text).query
                self.assertIn(keep, query)
                self.assertNotIn(drop, query)

    def test_unknown_status_keeps_affirmative_findings(self):
        self.assertIn(
            "cancer", read_note("Breast cancer receptor status unknown.").query
        )
        self.assertIn(
            "aneurysm", read_note("Dx: aneurysm, rupture status unknown.").query
        )

    def test_family_and_current_subjects(self):
        self.assertEqual(
            self.local.predict(
                "Scabies. Rash between fingers, family members also affected."
            )[0],
            "1G04.Z",
        )
        q = read_note("His sister died of asthma but the patient has pneumonia.").query
        self.assertNotIn("asthma", q)
        self.assertIn("pneumonia", q)
        self.assertIn("death", read_note("Death of family member.").query)
        self.assertEqual(
            self.local.predict(
                "Her mother died of breast cancer at 51. Reason for visit: family history of breast cancer, referred for screening."
            )[0],
            "QC61.3",
        )

    def test_family_history_site_is_not_a_current_condition(self):
        self.assertEqual(
            self.local.predict("Family history of breast cancer.")[0], "QC61.3"
        )
        self.assertEqual(
            self.local.predict("Dx: pneumonia. Family history of breast cancer.")[0],
            "CA40.Z",
        )

    def test_relative_ownership_across_languages(self):
        for note in (
            "Su madre tiene diabetes tipo 2 pero el paciente tiene asma.",
            "Sa mère a un diabète mais le patient a de l'asthme.",
            "Sua mãe tem diabetes mas a paciente tem asma.",
        ):
            with self.subTest(note=note):
                q = read_note(note).query
                self.assertFalse(any(t.startswith("diabet") for t in q))
                self.assertTrue(any(t.endswith(("asma", "asthme")) for t in q))

    def test_status_unknown_and_positive_contrasts(self):
        for statement, code in (
            ("subarachnoid haemorrhage, aneurysm status unknown", "8B01.2"),
            ("subarachnoid haemorrhage", "8B01.2"),
            ("aneurysmal subarachnoid haemorrhage", "8B01.0"),
            ("non-aneurysmal subarachnoid haemorrhage", "8B01.1"),
        ):
            with self.subTest(statement=statement):
                self.assertEqual(self.local.predict("Dx: " + statement)[0], code)

    def test_explicit_type_without_header(self):
        for note, code in (
            ("Type 2 diabetes mellitus.", "5A11"),
            ("Type 1 diabetes mellitus.", "5A10"),
        ):
            with self.subTest(note=note):
                self.assertEqual(self.local.predict(note)[0], code)

    def test_type_unspecified_and_other_specified_differ(self):
        self.assertEqual(self.local.predict("Diabetes mellitus.")[0], "5A14")
        self.assertEqual(
            self.local.predict("Taking metformin. Dx: diabetes mellitus.")[0], "5A14"
        )
        for text, expected in (
            ("Dx: diabetes mellitus.", "5A14"),
            ("Dx: diabetes mellitus, other specified type.", "5A13"),
            ("Dx: type 2 diabetes mellitus.", "5A11"),
            ("Type 1 diabetes mellitus. Dx: diabetes mellitus.", "5A13"),
            ("Family history of Dx: diabetes mellitus.", "5A13"),
        ):
            with self.subTest(text=text):
                self.assertEqual(refine(text, ["5A13"], self.mms)[0], expected)
