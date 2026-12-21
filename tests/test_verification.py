"""Synthetic evidence checks. These are independent of any benchmark labels."""

from pathlib import Path
from unittest import TestCase

from icdcoder import CodeIndex, LocalCoder, MMS
from icdcoder.aliases import load_aliases

from icdcoder.verification import verify as rerank


class EvidenceTest(TestCase):
    @classmethod
    def setUpClass(cls):
        mms = MMS.load("public/data/mms-2026-01.json")
        cls.local = LocalCoder(
            mms,
            CodeIndex(mms, load_aliases(sorted(Path("data/aliases").glob("*.jsonl")))),
        )

    def check(self, note, choices, expected):
        snapshot = list(choices)
        ranked = rerank(note, choices, self.local)
        self.assertEqual(choices, snapshot)
        self.assertCountEqual(ranked, choices)
        self.assertEqual(ranked[0], expected)

    def test_active_diagnosis_over_background(self):
        self.check(
            "PMH: asthma. Impression: acute tonsillitis.",
            ["CA23.32", "CA03.Z"],
            "CA03.Z",
        )

    def test_mixed_negations(self):
        self.check("No fever. Presenting with asthma.", ["MG26", "CA23.32"], "CA23.32")
        self.check(
            "No asthma. Acute tonsillitis excluded. Dx: asthma.",
            ["CA23.32", "CA03.Z"],
            "CA23.32",
        )
        self.check(
            "No asthma or fever. Plan: discuss acute tonsillitis.",
            ["CA23.32", "MG26", "CA03.Z"],
            "CA23.32",
        )

    def test_current_visit_versus_symptom(self):
        self.check(
            "Fever for 3 days. Assessment: acute tonsillitis.",
            ["MG26", "CA03.Z"],
            "CA03.Z",
        )

    def test_focus_over_history_in_family(self):
        self.check("Asthma. FHx: acute tonsillitis.", ["CA03.Z", "CA23.32"], "CA23.32")
        self.check(
            "My mother has asthma. I have acute tonsillitis.",
            ["CA23.32", "CA03.Z"],
            "CA03.Z",
        )

    def test_contradictory_qualifier(self):
        self.check("Dx: acute otitis media.", ["AB01", "AB00"], "AB00")
        self.check("Dx: chronic otitis media.", ["AB00", "AB01"], "AB01")

    def test_preserve_close_alternatives(self):
        self.check("Asthma", ["CA23.32", "CA23.02"], "CA23.32")
        self.check("Acute tonsillitis", ["CA03.Z", "CA03.Y"], "CA03.Z")
        self.check("?", ["QF4Z"], "QF4Z")
        self.assertEqual(rerank("", [], self.local), [])

    def test_unresolved_keeps_original_order(self):
        self.check(
            "Discussed history. Plan: return if asthma worsens.",
            ["MG26", "CA23.32"],
            "MG26",
        )
        self.check(
            "Asthma. Dx: possible acute tonsillitis.", ["CA23.32", "CA03.Z"], "CA23.32"
        )
        self.check("Asthma. Dx: no fever.", ["CA23.32", "MG26"], "CA23.32")

    def test_do_not_drop_specificity(self):
        self.check(
            "Dx: asthma. Allergic symptoms triggered by pollen.",
            ["CA23.02", "CA23.32"],
            "CA23.02",
        )
        self.check(
            "Dx: essential hypertension. Systolic 158 mmHg.",
            ["BA00.2", "BA00.Z"],
            "BA00.2",
        )
        self.check("Headache associated with migraine.", ["8A80.0", "MB4D"], "8A80.0")

    def test_separate_current_assessment_from_problem_list(self):
        self.check(
            "Asthma. HTN stable on treatment. Dx: acute otitis media.",
            ["CA23.32", "BA00.Z", "AB00"],
            "AB00",
        )
        self.check(
            "Dx: acute otitis media. PMH: chronic otitis media.",
            ["AB01", "AB00"],
            "AB00",
        )

    def test_explicit_more_detailed_alternative(self):
        self.check(
            "Assessment: streptococcal tonsillitis.", ["CA03.Z", "CA03.0"], "CA03.0"
        )
        self.check("Dx: acute otitis media.", ["AB0Z", "AB00"], "AB00")

    def test_unsupported_specificity(self):
        self.check("Assessment: acute tonsillitis.", ["CA03.Z", "CA03.0"], "CA03.Z")
        self.check(
            "Dx: rule out pneumonia. Impression: asthma.",
            ["CA23.32", "CA40.Z"],
            "CA23.32",
        )

    def test_current_diagnosis_must_already_be_a_candidate(self):
        self.check("Dx: toxic multinodular goitre.", ["BA00.2", "5A02.2"], "5A02.2")
        self.check("Dx: hand eczema from rubber.", ["EK00.A", "EA80.Z"], "EK00.A")

    def test_uncertain_qualifiers_do_not_promote_alternative(self):
        for assessment in (
            "ruled out acute otitis media",
            "acute otitis media ruled out",
            "?acute otitis media",
            "acute otitis media?",
            "mother has acute otitis media",
        ):
            self.check(f"Asthma. Dx: {assessment}.", ["CA23.32", "AB00"], "CA23.32")
