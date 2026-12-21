"""Counterfactual checks for multilingual fallback. No model or network."""

import unittest

from common import build
from icdcoder.languages import expand_diagnosis


class TestLanguageContext(unittest.TestCase):
    def test_do_not_promote_a_relatives_or_historical_diagnosis(self):
        for note in (
            "FHx: Dx: asma.",
            "Family history: Dx: asma.",
            "Mère: diagnostic: asthme.",
            "Madre: diagnóstico: asma.",
            "PMH: Dx: asma.",
            "Antecedentes: diagnóstico: asma.",
            "Plan: Dx: asma.",
            "Mother's diagnosis: asma.",
            "疑似诊断：哮喘。",
            "Предварительный диагноз: астма.",
            "Se descarta diagnóstico: asma.",
            "No diagnostic: asthme.",
        ):
            with self.subTest(note=note):
                self.assertEqual(expand_diagnosis(note), note)

    def test_new_patient_clause_after_relative(self):
        note = "Mère: diagnostic: asthme. Diagnostic: pneumonie."
        self.assertIn("Dx: pneumonia", expand_diagnosis(note))
        self.assertEqual(build()[2].predict(note)[0], "CA40.Z")

    def test_explicit_assertions_without_colons(self):
        for note in (
            "Se confirma neumonía.",
            "Pneumonie confirmée.",
            "确诊为肺炎。",
            "निमोनिया की पुष्टि हुई।",
            "Пневмония подтверждена.",
        ):
            with self.subTest(note=note):
                self.assertIn("pneumonia", expand_diagnosis(note))
                self.assertEqual(build()[2].predict(note)[0], "CA40.Z")

    def test_do_not_translate_unresolved_clauses(self):
        for note in (
            "No se confirma neumonía.",
            "Pneumonie non confirmée.",
            "未确诊为肺炎。",
            "निमोनिया की पुष्टि नहीं हुई।",
            "Пневмония не подтверждена.",
            "Neumonía confirmada?",
            "诊断：肺炎待排。",
            "Diagnostic: asthme, pneumonie.",
            "Diagnostic: asthme de sa fille.",
            "诊断：肺炎？",
            "Diagnóstico: neumonía en estudio.",
            "UTI? Asma estable.",
            "Diagnostic: asthme. Diagnostic: pneumonie.",
            "Antecedentes familiares: neumonía confirmada.",
        ):
            with self.subTest(note=note):
                self.assertEqual(expand_diagnosis(note), note)

    def test_modifiers_and_subtypes(self):
        for note, reference in (
            ("Diagnóstico: migraña con aura.", "Migraine with aura"),
            ("Диагноз: мигрень без ауры.", "Migraine without aura"),
            ("Impressão: bronquite aguda.", "Acute bronchitis"),
            ("诊断：1型糖尿病。", "Type 1 diabetes mellitus"),
            ("Diagnóstico: diabetes tipo 2.", "Type 2 diabetes mellitus"),
            ("निदान: आयरन की कमी से एनीमिया।", "Iron deficiency anaemia"),
            ("Diagnostic final : sinusite aiguë.", "Acute sinusitis"),
        ):
            with self.subTest(note=note):
                self.assertIn(reference.lower(), expand_diagnosis(note).lower())
                local = build()[2]
                self.assertEqual(
                    local.predict(note)[0], local.predict("Dx: " + reference)[0]
                )

    def test_ambiguous_acronyms_and_compounds(self):
        for note in (
            "Dx: ASMA.",
            "Dx: TOS.",
            "Dx: ASMA with fever.",
            "Dx: ASMA con fiebre.",
            "Dx: SIDA.",
            "Dx: history of asthma.",
        ):
            self.assertEqual(expand_diagnosis(note), note)

    def test_clinical_terminology(self):
        for note, expected in (
            ("Diagnóstico: estenosis de válvula mitral.", "mitral valve stenosis"),
            ("Diagnóstico: estenosis de válvula pulmonar.", "pulmonary valve stenosis"),
            ("Diagnóstico: meningitis viral.", "viral meningitis"),
            ("Diagnóstico: meningitis bacteriana.", "bacterial meningitis"),
            ("Impressão: miocardite.", "myocarditis"),
            ("Diagnostic: péricardite.", "pericarditis"),
            ("Diagnóstico: bursitis.", "bursitis"),
        ):
            with self.subTest(note=note):
                self.assertIn(expected, expand_diagnosis(note).lower())

    def test_unknown_or_negated_term_never_dropped(self):
        for note in (
            "Diagnóstico: meningitis no viral.",
            "Diagnostic: suspicion de péricardite.",
            "Diagnostic: péricardite ancienne.",
            "Antecedentes: meningitis bacteriana.",
            "Plan: Diagnóstico: miocardite.",
            "Diagnóstico: estenosis leve sin confirmar.",
            "Dx: fever.",
            "Dx: my mother has pneumonia.",
        ):
            self.assertEqual(expand_diagnosis(note), note)

    def test_no_cross_line_history_or_uncertainty(self):
        for note in (
            "FHx:\nDx: asma.",
            "Mère:\nDiagnostic: asthme.",
            "Madre:\nDiagnóstico: neumonía.",
            "Family history:\nDiagnostic: asthme.",
            "Antecedentes familiares:\nDiagnóstico: asma.",
            "¿Diagnóstico: asma?",
            "?Diagnóstico: asma.",
            "Possible\nDiagnóstico: asma.",
        ):
            self.assertEqual(expand_diagnosis(note), note)

    def test_glossary_targets_and_aliases(self):
        from icdcoder.languages import _TABLES

        mms, _, local, _ = build()
        titles = {node.title.casefold(): code for code, node in mms.nodes.items()}
        for row in _TABLES["conditions"]:
            target, *forms = row.split("|")
            with self.subTest(target=target):
                # Some broad diagnoses exist only as a residual title.
                code = local.predict("Dx: " + target)[0]
                if target in titles:
                    self.assertEqual(code, mms.default_leaf(titles[target]))
                else:
                    self.assertTrue(
                        mms.nodes[code].title.casefold().startswith(target + ",")
                        or code
                        == {
                            "chickenpox": "1E90.Z",
                            "kidney stone": "GB70.0Z",
                            "hernia": "DD5Z",
                            "peptic ulcer": "DA61",
                            "insomnia": "7A0Z",
                            "epilepsy": "8A6Z",
                        }.get(target),
                        mms.nodes[code].title,
                    )
                for form in forms:
                    self.assertIn(
                        "Dx: " + target + "\n",
                        expand_diagnosis("Diagnóstico: " + form + "."),
                    )

    def test_documented_narrative_findings(self):
        for note in (
            "El examen confirma neumonía.",
            "La radiographie montre une pneumonie.",
            "خلال الفحص تم تأكيد الالتهاب الرئوي.",
            "检查结果显示肺炎。",
            "जाँच में निमोनिया की पुष्टि हुई।",
            "તપાસમાં ન્યુમોનિયા જણાયો.",
            "O exame confirmou pneumonia bacteriana.",
        ):
            with self.subTest(note=note):
                self.assertIn("pneumonia", expand_diagnosis(note))

    def test_narrative_requires_positive_patient_evidence(self):
        for note in (
            "La radiographie ne montre pas de pneumonie.",
            "El examen de mi padre confirma neumonía.",
            "No se ha confirmado neumonía.",
            "El examen confirma neumonía en la madre.",
            "El examen confirma neumonía o bronquitis.",
            "Un examen confirma neumonía atípica.",
            "जाँच में निमोनिया की पुष्टि नहीं हुई।",
            "لم يتم تأكيد الالتهاب الرئوي.",
            "检查结果显示无肺炎。",
            "Mère : la radiographie montre une pneumonie.",
            "अस्थमा है।",
            "Asma estable.",
            "曾经确诊为肺炎。",
            "Son asthme est traité. Mère asthmatique.",
            "Antecedentes: el examen confirma neumonía.",
        ):
            with self.subTest(note=note):
                self.assertEqual(expand_diagnosis(note), note)

    def test_conditional_and_family_findings(self):
        for note in (
            "Si se confirma asma.",
            "Si la radiographie montre une pneumonie.",
            "患者儿子确诊为肺炎。",
            "रोगी की बहन में दमा है।",
            "Se o exame confirmar pneumonia bacteriana.",
        ):
            with self.subTest(note=note):
                self.assertEqual(expand_diagnosis(note), note)
