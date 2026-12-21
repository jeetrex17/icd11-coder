"""The grading interface requires a suggestion even when a note is unreadable."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from common import build
from icdcoder.coder import Coder, Decision
from icdcoder.runner import Runner


class FallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, _, cls.local, _ = build()

    def test_reordered_title_and_definition_support(self):
        for note, code in (
            ("Hernia at the linea alba just above the umbilicus.", "DD54"),
            ("Colour change in scalp hair, acquired in adulthood.", "ED73.1Z"),
            ("Assessment: acute tonsillitis. History of lobar pneumonia and chronic hypertension.", "CA03.Z"),
            ("Dx: asthma. PMH: type 2 diabetes, hypertension, high blood pressure.", "CA23.32"),
        ):
            with self.subTest(note=note):
                choices = self.local.predict(note)
                self.assertEqual(choices[0], code)
                self.assertEqual(Coder(self.mms, self.local).decide(note).codes, choices)

    def test_unreadable_text_never_introduces_fever(self):
        for note in ("", "???", "完全无法识别", "અજાણ્યું"):
            self.assertEqual(self.local.predict(note), ["QF4Z"])

    def test_review_flag_is_separate_from_predictions_and_counts_final_answers(self):
        coder = Coder(self.mms, self.local)
        notes = [{"id": "x", "text": ""}, {"id": "y", "text": "Dx: asthma."}]
        with tempfile.TemporaryDirectory() as d:
            log = io.StringIO()
            out = Path(d) / "pred.jsonl"
            summary = Runner(coder, out, log=log).run(notes)
            self.assertEqual(summary["unspecified_contact"], 1)
            self.assertEqual([json.loads(line)["review_reason"] for line in log.getvalue().splitlines()],
                             ["no_specific_match", "local_only"])
            self.assertEqual(json.loads(out.read_text().splitlines()[0]), {"id": "x", "codes": ["QF4Z"]})

    def test_empty_input_does_not_ask_model_to_invent_diagnosis(self):
        coder = Coder(self.mms, self.local)
        client = Mock()
        coder.attach_model(client, Mock())
        self.assertEqual(coder.decide("   ").codes, ["QF4Z"])
        client.complete.assert_not_called()

    def test_successful_upgrade_clears_placeholder_count(self):
        coder = Coder(self.mms, self.local)
        client = Mock()
        client.budget.spent = 0.0
        client.budget.calls = 0
        coder.attach_model(client, Mock())
        coder.decide = Mock(return_value=Decision(["CA23.32"], "model"))
        with tempfile.TemporaryDirectory() as d:
            runner = Runner(coder, Path(d) / "out.jsonl")
            self.assertEqual(runner.run([{"id": "x", "text": "哮喘"}])["unspecified_contact"], 0)

    def test_relative_is_not_the_patient(self):
        complaint = "30M. My sister has swelling of feet during pregnancy. I have a headache."
        self.assertEqual(self.local.predict(complaint)[0], "MB4D")
        self.assertEqual(self.local.predict("My mother has asthma."), ["QF4Z"])
        self.assertEqual(self.local.predict("My mother has asthma, but I have a headache.")[0], "MB4D")
        self.assertEqual(self.local.predict("Mother: My child has asthma.")[0], "CA23.32")

    def test_long_exact_title_beats_related_definition(self):
        note = "Dx: Low grade squamous intraepithelial lesion of vagina."
        self.assertEqual(self.local.predict(note)[0], "GA14.6")

    def test_promoting_existing_choice_preserves_other_candidates(self):
        from icdcoder.rerank import preserve_choices

        original = ["A", "B", "C"]
        self.assertEqual(preserve_choices(original, ["B", "B1", "B2"]), ["B", "A", "C"])
        self.assertEqual(preserve_choices(original, ["C", "C1", "A"]), ["C", "A", "B"])
        self.assertEqual(preserve_choices(original, ["A", "D", "E"]), ["A", "D", "E"])
        self.assertEqual(preserve_choices(original, ["D", "D1", "A"]), ["D", "D1", "A"])
        self.assertEqual(preserve_choices(["A", "B"], ["B", "B1", "A"]), ["B", "A", "B1"])

    def test_normal_exam_does_not_identify_an_imaging_site(self):
        note = "CT head. Exam normal. Assessment: imaging finding reported. Clinical significance uncertain."
        self.assertEqual(self.local.predict(note)[0], "ME90")

    def test_switch_from_relative_to_patient(self):
        note = "My sister has asthma and the patient has a headache."
        self.assertEqual(self.local.predict(note)[0], "MB4D")
