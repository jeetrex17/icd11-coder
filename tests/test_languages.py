import unittest
from common import build
from icdcoder.languages import _GLOSSARY, expand_diagnosis


class LanguageTests(unittest.TestCase):
    def test_cannot_change_english_or_only_feature(self):
        for note in (
            "Dx: asthma.",
            "Conclusion: swelling.",
            "Diagnóstico: dolor abdominal.",
            "Symptoms: tos. Plan: follow up.",
            "Dx: ASMA pending",
            "Dx: pneumonia. No fever.",
            "PMH: asma. FHx: pumu.",
            "Diagnosis: high blood pressure.",
            "Asthma. ન્યુમોનિયા",
        ):
            self.assertEqual(expand_diagnosis(note), note)

    def test_excluded_conditions(self):
        for note in (
            "Diagnóstico: sin neumonía.",
            "निदान: दमा नहीं।",
            "诊断：无肺炎。",
            "Diagnóstico: asma descartada.",
            "Diagnóstico: posible asma.",
            "Diagnóstico: ¿asma?",
            "निदान: अस्थमा?",
            "Dx: no asma.",
        ):
            self.assertEqual(expand_diagnosis(note), note)

    def test_only_change_explicit_diagnosis(self):
        note = "Sin fiebre. Diagnóstico: asma. Plan: tratamiento."
        expanded = expand_diagnosis(note)
        self.assertIn("asthma", expanded)
        self.assertIn("Sin fiebre.", expanded)
        self.assertIn("Plan: tratamiento.", expanded)

    def test_english_and_non_english_agree(self):
        _, _, local, coder = build()
        for note in (
            "નિદાન: દમ",
            "निदान: दमा।",
            "诊断：哮喘。",
            "التشخيص: الربو",
            "Диагноз: астма",
            "Utambuzi: pumu",
            "Diagnóstico: asma",
            "Diagnostic: asthme",
        ):
            with self.subTest(note=note):
                self.assertEqual(local.predict(note)[0], "CA23.32")
                self.assertEqual(coder.decide(note).codes, local.predict(note))

    def test_table_boundary(self):
        self.assertEqual(_GLOSSARY["نزيف"], "bleeding")

    def test_generic_fields_cannot_introduce_a_specific_diagnosis(self):
        _, _, local, coder = build()
        for note in (
            "Diagnóstico: infección.",
            "Diagnóstico: sangrado.",
            "التشخيص: نزيف",
            "诊断：出血。",
            "Diagnóstico: inflamación.",
            "Diagnóstico: cáncer.",
            "Diagnóstico: fractura.",
            "Diagnostic: otite moyenne.",
            "Diagnóstico: SIDA.",
            "诊断：脑卒中。",
            "Diagnóstico: artritis.",
        ):
            with self.subTest(note=note):
                self.assertEqual(expand_diagnosis(note), note)
                self.assertEqual(
                    coder.decide(note).codes,
                    local.predict_analysis(local.analyse(note)),
                )

    def test_one_full_note_pass(self):
        from unittest.mock import patch

        _, _, local, coder = build()
        with patch.object(local, "analyse", wraps=local.analyse) as analyse:
            coder.decide("Asthma.")
            self.assertEqual(analyse.call_count, 1)

    def test_no_partial_translation_of_unknown_context(self):
        for note in (
            "Diagnóstico: asma a descartar.",
            "Diagnóstico: asma en la madre.",
            "诊断：不考虑肺炎。",
            "Diagnóstico: asma (-)",
            "Diagnóstico: asma en estudio",
            "নির্ণয়: সম্ভাব্য হাঁপানি",
        ):
            self.assertEqual(expand_diagnosis(note), note)
        value = expand_diagnosis("Diagnóstico: neumonía con fiebre.")
        self.assertIn("fever", value)
        self.assertNotIn("bleeding", value)

    def test_failed_api_preserves_local_diagnosis(self):
        from icdcoder.coder import Coder
        from icdcoder.llm import LLMError
        from unittest.mock import Mock

        mms, _, local, _ = build()
        coder = Coder(mms, local)
        client = Mock()
        client.complete.side_effect = LLMError("rate")
        coder.attach_model(client, Mock())
        self.assertEqual(coder.decide("Diagnóstico: asma.").codes[0], "CA23.32")
        client.complete.side_effect = None
        client.complete.return_value = Mock(text="{}", cost=0)
        self.assertEqual(coder.decide("诊断：哮喘").codes[0], "CA23.32")
