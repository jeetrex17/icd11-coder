"""Minimal pairs for documented diagnoses, negation and changes of subject."""

import unittest

from common import build
from icdcoder.languages import expand_diagnosis


class TestGlossaryReview(unittest.TestCase):
    def test_patient_diagnosis_and_translated_phrases(self):
        local = build()[2]
        for note, target in (
            (
                "Su madre tiene diabetes tipo 2. Diagnóstico: neumonía adquirida en la comunidad.",
                "pneumonia",
            ),
            ("诊断为社区获得性肺炎。", "pneumonia"),
            ("Diagnostic retenu : gonarthrose droite.", "osteoarthritis of knee"),
            (
                "निदान: जटिलता रहित फाल्सीपेरम मलेरिया।",
                "malaria due to plasmodium falciparum",
            ),
            (
                "निदान: तीव्र आंत्रशोथ।",
                "gastroenteritis or colitis without specification of origin",
            ),
            ("Heute wurde eine akute Pharyngitis festgestellt.", "acute pharyngitis"),
            ("Suspeita de sarampo, mas o exame confirmou varicela.", "chickenpox"),
            ("Sospecha de asma, pero el examen confirmó neumonía.", "pneumonia"),
        ):
            with self.subTest(note=note):
                self.assertIn(target, expand_diagnosis(note))
                self.assertEqual(
                    local.predict(note)[0], local.predict("Dx: " + target)[0]
                )

    def test_uncomplicated_is_a_modifier(self):
        local = build()[2]
        for phrase in (
            "infección urinaria no complicada",
            "infección urinaria sin complicaciones",
            "infection urinaire sans complications",
            "infecção urinária sem complicações",
            "无并发症尿路感染",
        ):
            with self.subTest(phrase=phrase):
                text = "Dx: " + phrase
                self.assertIn("uncomplicated", expand_diagnosis(text))
                self.assertEqual(
                    local.predict(text)[0],
                    local.predict("Dx: urinary tract infection")[0],
                )

    def test_contrast_and_qualifier_require_complete_positive_evidence(self):
        for note in (
            "Diagnóstico: no infección urinaria complicada.",
            "Diagnóstico: sin infección urinaria no complicada.",
            "Diagnóstico: infección urinaria sin complicaciones en su madre.",
            "Diagnóstico: infección urinaria no complicada descartada.",
            "Diagnóstico: neumonía adquirida en la comunidad probable.",
            "诊断为疑似社区获得性肺炎。",
            "निदान: फाल्सीपेरम मलेरिया नहीं।",
            "Seu pai com suspeita de sarampo, mas o exame confirmou varicela.",
            "Suspeita de asma, mas o exame não confirmou pneumonia.",
            "Suspeita de sarampo, mas o exame confirmou varicela na mãe.",
            "Sospecha de asma, pero el examen confirmó neumonía o bronquitis.",
            "Sospecha de asma, pero el examen confirmó neumonía?",
            "Sospecha de asma, pero el examen confirmó neumonía. Diagnóstico: asma.",
        ):
            with self.subTest(note=note):
                self.assertEqual(expand_diagnosis(note), note)
