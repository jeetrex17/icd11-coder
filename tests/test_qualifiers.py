import unittest
from pathlib import Path
from icdcoder import MMS
from icdcoder.qualifiers import refine


class TestQualifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms = MMS.load(Path("public/data/mms-2026-01.json"))

    def check(self, text, codes, wanted):
        orig = codes[:]
        result = refine(text, codes, self.mms)
        self.assertEqual(result[0], wanted)
        self.assertEqual(len(result), len(set(result)))
        self.assertLessEqual(len(result), 3)
        self.assertEqual(orig, codes)

    def test_contrasting_qualifiers(self):
        self.check("Dx: diabetic ketoacidosis with coma.", ["5A22.0"], "5A22.3")
        self.check("Dx: diabetic ketoacidosis without coma.", ["5A22.3"], "5A22.0")
        self.check("Lumbar disc degeneration. No prolapsed disc.", ["FA80.9"], "FA80.8")

    def test_avoid_inference(self):
        for note in (
            "PMH: coma. Dx: diabetic ketoacidosis.",
            "Diabetic ketoacidosis. Possible coma.",
            "No diabetic ketoacidosis. Coma.",
            "Diabetic ketoacidosis, coma excluded.",
            "Diabetic ketoacidosis. Family history of coma.",
            "Diabetic ketoacidosis. Earlier coma ruled out.",
        ):
            self.check(note, ["5A22.0"], "5A22.0")

    def test_detail_in_assessment(self):
        self.check("Dx: internal hordeolum.", ["9A01.2Z"], "9A01.21")
        self.check("A: chemical colitis.", ["DB33.43"], "DB33.40")
        self.check("A: possible external hordeolum.", ["9A01.2Z"], "9A01.2Z")
        self.check("A: cyclical pelvic pain.", ["GA34.3"], "GA34.20")

    def test_parent_when_unspecified(self):
        self.check(
            "Diagnosis: opioid-induced mental and behavioural disorder, specific type unknown.",
            ["6C43.70"],
            "6C43.7",
        )
        self.check("Diagnosis: opioid-induced mood disorder.", ["6C43.70"], "6C43.70")
        self.check("Dx: chronic pharyngitis.", ["CA09.2"], "CA09.2")
        self.check(
            "Assessment: chronic rhinitis, nasopharyngitis or pharyngitis.",
            ["CA09.2"],
            "CA09",
        )

    def test_no_scope_leak(self):
        for note in (
            "Diabetic ketoacidosis. Her father had coma.",
            "Diabetic ketoacidosis. If coma, reassess.",
            "Diabetic ketoacidosis. Risk of coma.",
            "Diabetic ketoacidosis. Coma?",
            "Diabetic ketoacidosis. Denies coma.",
            "Diabetic ketoacidosis. Education on coma.",
        ):
            self.check(note, ["5A22.0"], "5A22.0")
        self.check("Dx: external hordeolum (possible).", ["9A01.2Z"], "9A01.2Z")
        self.check(
            "Dx: chronic rhinitis. PMH: chronic pharyngitis.", ["CA09.0"], "CA09.0"
        )
        self.assertEqual(refine("no note", [], self.mms), [])

    def test_acronym(self):
        self.check("Dx: ADHD, combined presentation.", ["6A05.1"], "6A05.2")

    def test_explicit_detail_elsewhere(self):
        self.check("Dx: COVID-19. Virus identified.", ["RA01.0"], "RA01.0")
        self.check(
            "Dx: lumbar disc degeneration with prolapsed disc.", ["FA80.9"], "FA80.9"
        )
        self.check(
            "Lumbar disc degeneration. PMH: no prolapsed disc.", ["FA80.9"], "FA80.9"
        )
        self.check(
            "Dx: cyclic pelvic pain associated with menses.", ["GA34.3"], "GA34.20"
        )

    def test_global_exact(self):
        self.check("Dx: migraine with aura.", ["8A80.0"], "8A80.1Z")
        self.check("Dx: migraine without aura.", ["8A80.Z"], "8A80.0")
        self.check("Dx: Type 2 diabetes mellitus.", ["5A13"], "5A11")
        self.check("Dx: Type 2 diabetes mellitus?", ["5A13"], "5A13")

    def test_guard_prefixed_assessments(self):
        for prefix in (
            "Family history of ",
            "Previous ",
            "Mother’s ",
            "PMH: ",
            "FHx:\n",
            "Plan:\n",
            "Rule out ",
        ):
            self.check(prefix + "Dx: migraine without aura.", ["8A80.Z"], "8A80.Z")
        self.check(
            "Dx: opioid-induced mental and behavioural disorder. No mood symptoms.",
            ["6C43.70"],
            "6C43.7",
        )
        self.check("Dx: asthma.", ["CA23.02"], "CA23.02")

    def test_remove_opposite(self):
        self.assertEqual(
            refine(
                "Dx: Diabetic ketoacidosis with coma.",
                ["5A22.0", "5A22.3", "5A22.Z"],
                self.mms,
            ),
            ["5A22.3", "5A22.Z"],
        )
        self.assertEqual(
            refine("Dx: migraine with aura.", ["8A80.0"], self.mms), ["8A80.1Z"]
        )

    def test_not_automatically_causal(self):
        for statement in (
            "Diabetic ketoacidosis. Coma after trauma.",
            "Diabetic ketoacidosis, coma due to trauma.",
            "Diabetic ketoacidosis, coma secondary to intoxication.",
            "Diabetic ketoacidosis. Coma unrelated to diabetes.",
            "Diabetic ketoacidosis. Patient recovered from coma several years ago.",
        ):
            self.check(statement, ["5A22.0"], "5A22.0")

    def test_polarity_cannot_override_background_heading(self):
        for heading in ("FHx:", "PMH:", "Plan:", "Family history:", "Mother:"):
            self.check(
                heading + "\nDx: diabetic ketoacidosis with coma.", ["5A22.0"], "5A22.0"
            )
