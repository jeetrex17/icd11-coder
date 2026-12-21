"""The note reader: what counts as the diagnosis, what is background, what is negated."""
from __future__ import annotations

import unittest

from icdcoder.text import read_note, terms


def w(text: str, term: str) -> float:
    return read_note(text).query.get(term, 0.0)


def spans(text: str):
    nt = read_note(text)
    return [( [t for t, _ in s], bg, si) for s, bg, si in zip(nt.spans, nt.bg, nt.sent)]


class TestTerms(unittest.TestCase):
    def test_tokenising_folds_plurals_and_spellings(self):
        self.assertEqual(terms("Pneumonia, unspecified"), ["pneumonia"])
        self.assertEqual(terms("Diarrhoea"), terms("diarrhea"))  # British and American spellings meet
        self.assertEqual(terms("infections"), ["infection"])
        self.assertEqual(terms("sinusitis"), ["sinusitis"])  # not folded to "sinusiti"

    def test_accented_words_use_the_same_tokens_as_ascii(self):
        self.assertEqual(terms("Behçet disease"), terms("Behcet disease"))
        self.assertEqual(terms("Guillain-Barré"), terms("Guillain-Barre"))


class TestContext(unittest.TestCase):
    def test_the_assessment_outweighs_the_history(self):
        self.assertGreater(w("A: Pneumonia. P: amoxicillin.", "pneumonia"), w("PMH: pneumonia in 2019.", "pneumonia"))

    def test_narrative_conclusion_cues(self):
        self.assertGreater(w("This looks like asthma.", "asthma"), w("Cousin has asthma.", "asthma"))
        self.assertFalse(any(read_note("Infection of unknown origin.").bg))

    def test_a_stable_comorbidity_is_background_however_it_is_worded(self):
        for text in (
            "Stable HTN on amlodipine 5 mg daily.",
            "HTN stable on amlodipine 5 mg daily.",
            "Hypertension controlled on amlodipine.",
            "HTN controlled.",
            "Well controlled diabetes on metformin.",
            "PMH: asthma.",
            "PMH: diagnosis of asthma.",
            "History of diagnosis of diabetes.",
            "Known hypertensive on nifedipine.",
        ):
            with self.subTest(text=text):
                nt = read_note(text)
                self.assertTrue(all(nt.bg), "the clause was not marked background")
                self.assertLessEqual(max(nt.query.values(), default=0.0), 1.0)

    def test_stable_angina_is_a_diagnosis(self):
        self.assertFalse(any(read_note("Dx: stable angina.").bg))
        self.assertGreater(w("Dx: stable angina.", "angina"), 2.0)

    def test_stable_vitals_do_not_make_the_diagnosis_background(self):
        text = "Assessment: pneumonia. Vitals stable, comfortable."
        nt = read_note(text)
        i = [k for k, (toks, _, _) in enumerate(spans(text)) if "pneumonia" in toks]
        self.assertEqual(len(i), 1)
        self.assertFalse(nt.bg[i[0]])

    def test_a_referral_letter_opener_is_a_diagnosis_not_a_plan(self):
        text = "I am referring this woman for assessment of psoriasis with a specified distribution."
        nt = read_note(text)
        i = [k for k, (toks, _, _) in enumerate(spans(text)) if "psoriasis" in toks]
        self.assertFalse(nt.bg[i[0]])

    def test_a_plan_sentence_that_repeats_the_phrase_does_not_hide_the_diagnosis(self):
        # the only exact phrase is in the plan; "generally disturbed sleep" in the history is still the diagnosis
        text = "Attended with several weeks of generally disturbed sleep. Will return sooner if the sleep disturbance persists."
        nt = read_note(text)
        i = [k for k, (toks, _, _) in enumerate(spans(text)) if "disturbed" in toks]
        self.assertFalse(nt.bg[i[0]])


class TestNegation(unittest.TestCase):
    def test_negated_terms_do_not_count(self):
        self.assertEqual(w("No cough or fever.", "cough"), 0.0)
        self.assertEqual(w("Denies chest pain.", "pain"), 0.0)
        self.assertEqual(w("Malaria test negative.", "malaria"), 0.0)
        self.assertEqual(w("HIV test (PITC): negative.", "hiv"), 0.0)

    def test_negative_tests_do_not_leave_positive_phrase_matches(self):
        for note in ("Malaria test negative.", "HIV test: negative.", "Pneumonia excluded."):
            self.assertNotIn(terms(note)[0], [term for span, _, _ in spans(note) for term in span])

    def test_a_negative_test_does_not_negate_the_following_diagnosis_or_its_neighbour(self):
        for text, dx, test in (
            ("Dx: Pneumonia HIV test: negative.", "pneumonia", "hiv"),
            ("Dx: Pneumonia malaria RDT negative.", "pneumonia", "malaria"),
            ("Dx: Asthma COVID PCR negative.", "asthma", "covid"),
            ("Dx: Asthma HIV rapid antigen test negative.", "asthma", "hiv"),
            ("Dx: Pneumonia HIV negative.", "pneumonia", "hiv"),
            ("Diagnosis: Asthma COVID negative.", "asthma", "covid"),
            ("Dx: Pneumonia HIV test is neg.", "pneumonia", "hiv"),
        ):
            self.assertGreater(w(text, dx), 0)
            self.assertEqual(w(text, test), 0)
            self.assertIn(dx, [term for span, _, _ in spans(text) for term in span])

    def test_later_confirmation_still_matches(self):
        note = "Malaria negative last week but malaria now confirmed."
        self.assertEqual([term for span, _, _ in spans(note) for term in span].count("malaria"), 1)

    def test_a_contrast_ends_the_negation(self):
        self.assertGreater(w("No cough but fever for two days.", "fever"), 0.0)

    def test_a_considered_diagnosis_is_weak(self):
        self.assertLess(w("Febrile, ?malaria, ?typhoid.", "malaria"), w("Diagnosed with malaria.", "malaria"))


class TestSentences(unittest.TestCase):
    def test_clauses_of_one_sentence_share_a_number(self):
        s = spans("This is chickenpox, and it looks uncomplicated. Start calamine.")
        self.assertEqual(len(s), 3)
        self.assertEqual(s[0][2], s[1][2])
        self.assertNotEqual(s[1][2], s[2][2])

    def test_weights_without_the_low_discount(self):
        nt = read_note("DVT left leg.")
        self.assertGreater(nt.plain["leg"], nt.query["leg"])
        self.assertEqual(nt.plain["dvt"], nt.query["dvt"])


class TestNoteShapes(unittest.TestCase):
    def test_transcript_speaker_weights(self):
        self.assertGreater(w("Doctor: this is pneumonia.\nPatient: I have a cough.", "pneumonia"), w("Doctor: this is pneumonia.\nPatient: I have a pneumonia.", "pneumonia") * 0.99)
        self.assertGreater(w("Doctor: you have asthma.", "asthma"), w("Patient: maybe asthma?", "asthma"))

    def test_empty_and_unreadable_notes_do_not_crash(self):
        for text in ("", "   ", "\n\n", "12345", "???", "😂"):
            with self.subTest(text=text):
                read_note(text)


if __name__ == "__main__":
    unittest.main()
