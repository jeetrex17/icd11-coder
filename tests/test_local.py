"""The lexical coder and the pieces of the model path that need no model."""
from __future__ import annotations

import unittest

from common import build

from icdcoder.candidates import outline
from icdcoder.prompts import fill, json_object, strings


class TestLexicalCoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, cls.index, cls.local, cls.coder = build()

    def codes(self, text: str) -> list[str]:
        return self.local.predict(text)

    def test_common_notes(self):
        cases = {
            "28M with fever and a sore throat. Dx: acute tonsillitis.": "CA03.Z",  # no organism given
            "4F with wheeze and night cough. Asthma. Start salbutamol inhaler.": "CA23.32",
            "Asthma attack, speaking in full sentences.": "CA23.30",
            "55F, burning when passing urine. UTI. Nitrites positive.": "GC08.Z",  # site not specified, organism not given
        }
        for text, code in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.codes(text)[0], code)

    def test_unspecified_answer_keeps_its_other_specified_twin(self):
        note = "Dx: acute tonsillitis. Fatigue and cough. Fever."
        codes = self.codes(note)
        self.assertEqual(codes, self.local.analyse(note).predict())
        self.assertEqual(codes[0], "CA03.Z")
        self.assertIn("CA03.Y", codes)

    def test_plain_words_for_common_conditions_find_their_family(self):
        # their ICD-11 titles say "Bacterial cellulitis, erysipelas or
        # lymphangitis", "Zoster", "Strain or sprain of ankle" (DECISIONS.md entry 25)
        cases = {
            "58M R lower leg red, hot, swollen x3d. Dx: cellulitis R leg. Flucloxacillin.": "1B70",
            "71M painful vesicular rash L T6 dermatome. Shingles. Acyclovir.": "1E91",
            "Twisted R ankle playing football. Sprained ankle. RICE.": "ND14.7",
        }
        for text, prefix in cases.items():
            with self.subTest(text=text):
                self.assertTrue(self.codes(text)[0].startswith(prefix), self.codes(text))

    def test_detail_in_the_same_sentence_decides_the_level(self):
        self.assertEqual(self.codes("This is chickenpox, and it looks uncomplicated. Calamine lotion.")[0], "1E90.0")
        self.assertEqual(self.codes("Chickenpox with pneumonia. Admit.")[0][:4], "1E90")

    def test_a_symptom_in_another_sentence_does_not_make_a_more_specific_code(self):
        # "cough" two sentences away from "Asthma." is a symptom, not "cough variant asthma"
        codes = self.codes("4F with wheeze and night cough. Asthma. Start salbutamol inhaler.")
        self.assertEqual(codes[0], "CA23.32")
        self.assertNotIn("CA23.22", codes)

    def test_category_level_answers(self):
        # DECISIONS.md entry 17
        self.assertEqual(self.codes("55M on MDT for lepromatous leprosy. Today with a leprosy reaction, type not yet determined. Plan: steroids.")[0], "1B20.2")
        self.assertEqual(self.codes("55M on MDT. Type II leprosy reaction with new skin lesions. Plan: steroids.")[0], "1B20.21")
        self.assertEqual(self.codes("60F. DVT. Start anticoagulation.")[0], "BD71")
        self.assertEqual(self.codes("60F. DVT left leg. Start anticoagulation.")[0], "BD71.4")
        self.assertEqual(self.codes("3M child with cough and runny nose. URTI. Paracetamol.")[0], "CA07.0")
        self.assertIn(self.codes("32F with fever and cough, rapid antigen test pending. Triage impression: COVID-19.")[0], self.mms.subtree("RA01"))

    def test_every_answer_is_a_category_in_the_release_and_there_are_at_most_three(self):
        for text in ("", "nonsense words only qwerty", "28M fever", "Patient: I am fine today.", "The quick brown fox jumps over the lazy dog."):
            with self.subTest(text=text):
                codes = self.codes(text)
                self.assertTrue(1 <= len(codes) <= 3)
                self.assertTrue(all(c in self.mms for c in codes))

    def test_an_ancestor_is_never_returned_when_an_unspecified_child_exists(self):
        for text in ("Asthma.", "Gout.", "OA of the knee.", "Pneumonia.", "Heart failure.", "Hypertension."):
            with self.subTest(text=text):
                for c in self.codes(text):
                    if not self.mms.is_leaf(c):
                        self.assertIsNone(self.mms.unspecified_child(c), c)


class TestBackground(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, cls.index, cls.local, cls.coder = build()

    def test_the_stable_comorbidity_is_marked_and_the_diagnosis_is_not(self):
        an = self.local.analyse("42F seen for movement-related mechanical dysfunction with activity-associated discomfort. HTN stable on amlodipine. Plan: paracetamol PRN.")
        self.assertIn("BA00", {u.root for u in an.units if u.background})
        new = self.local.analyse("Essential hypertension, found today at 168/100. Start amlodipine.").units[0]
        self.assertEqual(new.root, "BA00")
        self.assertFalse(new.background)

    def test_background_subtrees_are_left_out_of_the_candidate_list(self):
        an = self.local.analyse("45M, s/p truncus repair, review: acquired change of truncal neoaortic valve. HTN stable on amlodipine 5 mg daily. Continue current meds.")
        shown = [u for u in an.units if not u.background]
        text, n = outline(self.mms, shown, {c: h.full for c, h in an.hits.items()})
        self.assertNotIn("BA00 ", text)
        self.assertTrue(text.strip())  # and the rest of the note's families still are

    def test_a_tag_marks_background_when_it_is_all_there_is(self):
        an = self.local.analyse("HTN stable on amlodipine. Continue.")
        self.assertTrue(an.units[0].background)
        text, n = outline(self.mms, an.units, {c: h.full for c, h in an.hits.items()})
        self.assertIn("[background", text)


class TestModelPathPlumbing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, cls.index, cls.local, cls.coder = build()

    def test_a_promoted_code_is_inside_the_candidate_list_and_does_not_change_the_first_pick(self):
        # 5D46 shares no word with this note, so lexical retrieval never offers it
        note = "34F seen after surgery, tired, low BP. Dx: acute tonsillitis."
        plain = self.local.analyse(note)
        self.assertNotIn("5D46", [u.root for u in plain.units])
        an = self.local.analyse(note, promote=["5D46", "nonsense"])
        roots = [u.root for u in an.units]
        self.assertEqual(roots[0], plain.units[0].root)
        self.assertLessEqual(roots.index("5D46"), 2)
        self.assertEqual(len(roots), len(set(roots)))
        text, _ = outline(self.mms, an.units, {}, max_codes=220)
        self.assertIn("5D46 ", text)

    def test_the_residual_twin_is_the_other_residual_sibling(self):
        self.assertEqual(self.mms.residual_twin("8E22.Z"), ["8E22.Y"])
        self.assertEqual(self.mms.residual_twin("8E22.Y"), ["8E22.Z"])
        self.assertEqual(self.mms.residual_twin("CA03.Z"), ["CA03.Y"] if "CA03.Y" in self.mms else [])
        self.assertEqual(self.mms.residual_twin("RA01"), [])
        self.assertEqual(self.mms.residual_twin("nope"), [])

    def test_valid_forces_down_to_the_no_detail_code_and_keeps_categories(self):
        self.assertEqual(self.coder.valid(["CA23", "1B20.2", "CA23.32", "not a code", "MA12"]), ["CA23.32", "1B20.2", "MA12"])
        self.assertEqual(self.coder.valid([]), [])
        self.assertEqual(self.coder.valid(["1B20.20", "ca23", "CA23", "1B20.20"]), ["1B20.20", "CA23.32"])

    def test_outline_indents_by_depth_and_shows_the_category(self):
        an = self.local.analyse("55M on MDT for lepromatous leprosy. Today with a leprosy reaction, type not yet determined.")
        text, n = outline(self.mms, an.units, {c: h.full for c, h in an.hits.items()})
        lines = text.splitlines()
        self.assertIn("1B20 Leprosy", lines)  # the top-level code, unindented
        self.assertIn("  1B20.2 Leprosy reactions", lines)  # one level down
        self.assertIn("    1B20.20 Type I leprosy reaction", lines)

    def test_strings_reads_lists_of_strings_and_ignores_the_rest(self):
        self.assertEqual(strings(["a", "b", "c", "d"], 2), ["a", "b"])
        self.assertEqual(strings("CA23.32", 3), ["CA23.32"])
        self.assertEqual(strings([1, None, {"x": 1}], 3), [])

    def test_offline_the_coder_answers_from_retrieval_only(self):
        self.assertFalse(self.coder.online)
        d = self.coder.decide("Asthma attack, speaking in full sentences.")
        self.assertEqual(d.source, "local")
        self.assertEqual(d.codes[0], "CA23.30")
        self.assertEqual(d.patient, "not stated")


class TestPrompts(unittest.TestCase):
    def test_fill_leaves_json_braces_alone(self):
        out = fill('Return {{"codes": ["{x}"]}}', x="CA23")
        self.assertEqual(out, 'Return {"codes": ["CA23"]}')

    def test_json_object_survives_fences_and_prose(self):
        obj = {"codes": ["CA23.32"], "why": "asthma, no\nsubtype given"}
        raw = 'Sure! ```json\n' + '{"codes": ["CA23.32"], "why": "asthma, no\nsubtype given"}' + '\n``` Hope that helps.'
        self.assertEqual(json_object(raw), obj)

    def test_json_object_gives_up_without_an_object(self):
        with self.assertRaises(ValueError):
            json_object("I cannot help with that.")


if __name__ == "__main__":
    unittest.main()
