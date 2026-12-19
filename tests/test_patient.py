"""Reading the patient from the note: every case here was once got wrong (DECISIONS.md entry 6)."""
from __future__ import annotations

import unittest

from icdcoder.patient import Patient, blood_pressure, fit, read_patient


class TestAgeAndSex(unittest.TestCase):
    def test_shorthand_age_and_sex(self):
        p = read_patient("28M with fever and a sore throat.")
        self.assertEqual((p.age_years, p.sex), (28, "M"))
        p = read_patient("24F, lower abdominal pain x2 days.")
        self.assertEqual((p.age_years, p.sex), (24, "F"))

    def test_a_digit_next_to_a_letter_is_not_two_ages(self):
        # "\\b" does not exist between a digit and a letter, which once made "28M" an age of 1
        self.assertEqual(read_patient("28M").age_years, 28)
        self.assertEqual(read_patient("5F").age_years, 5)

    def test_durations_are_not_ages(self):
        self.assertIsNone(read_patient("Cough x2yrs, getting worse.").age_years)
        self.assertIsNone(read_patient("Started 6 months ago with joint pain.").age_years)
        self.assertIsNone(read_patient("On treatment for 3 weeks.").age_years)

    def test_words_and_phrases_for_age(self):
        self.assertEqual(read_patient("A six-year-old boy with wheeze.").age_years, 6)
        self.assertEqual(read_patient("45 year old lady, headache.").age_years, 45)
        self.assertEqual(read_patient("Aged 30, pregnant.").age_years, 30)
        self.assertAlmostEqual(read_patient("6 month old baby, fever.").age_years, 0.5)
        self.assertAlmostEqual(read_patient("2 month old baby, fever.").age_years, 2 / 12)

    def test_sex_from_words_when_there_is_no_shorthand(self):
        self.assertEqual(read_patient("A 30 year old woman with dysuria.").sex, "F")
        self.assertEqual(read_patient("Gentleman of 60, chest pain.").sex, "M")
        self.assertIsNone(read_patient("60 years old, chest pain.").sex)

    def test_pregnancy(self):
        self.assertTrue(read_patient("27F, 32 weeks pregnant, heartburn.").pregnant)
        self.assertTrue(read_patient("Gravida 2, 16 weeks.").pregnant)
        self.assertFalse(read_patient("Pregnancy test negative.").pregnant)
        self.assertFalse(read_patient("28M, abdominal pain.").pregnant)  # a male is not pregnant
        self.assertFalse(read_patient("6F, fever.").pregnant)  # neither is a child
        self.assertIsNone(read_patient("30F, cough.").pregnant)  # nothing said either way

    def test_describe(self):
        self.assertEqual(Patient(28, "M", False).describe(), "age 28, male, not pregnant")
        self.assertEqual(Patient().describe(), "")


class TestBloodPressure(unittest.TestCase):
    def test_reads_each_measurement(self):
        self.assertEqual(blood_pressure("BP 156/98. Repeat 150/95."), [(156, 98), (150, 95)])
        self.assertEqual(blood_pressure("BP 128/78 mmHg, pulse 76."), [(128, 78)])
        self.assertEqual(blood_pressure("BP 120/80"), [(120, 80)])
        self.assertEqual(blood_pressure("pulse 76, temp 36.7"), [])

    def test_not_confused_with_other_pairs_of_numbers(self):
        self.assertEqual(blood_pressure("Wt 68kg, Hb 11.2 g/dL"), [])
        self.assertEqual(blood_pressure("CD4 350/ 12%"), [])


class TestFit(unittest.TestCase):
    def test_age_and_sex_rules(self):
        adult_man = Patient(40, "M")
        self.assertLess(fit("Hypertension, infantile", adult_man), 0.1)
        self.assertLess(fit("Benign prostatic hyperplasia", Patient(40, "F")), 0.1)
        self.assertLess(fit("Ovarian cyst", adult_man), 0.1)
        self.assertEqual(fit("Essential hypertension", adult_man), 1.0)

    def test_obstetric_codes(self):
        self.assertLess(fit("Pre-eclampsia", Patient(30, "F", False)), 0.1)
        self.assertGreater(fit("Pre-eclampsia", Patient(30, "F", True)), 1.0)
        self.assertEqual(fit("Pre-eclampsia", Patient(30, "F", None)), 1.0)

    def test_unknown_patient_never_penalises(self):
        self.assertEqual(fit(" anything at all ", Patient()), 1.0)


if __name__ == "__main__":
    unittest.main()
