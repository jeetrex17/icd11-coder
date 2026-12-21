"""Exercise positive findings and minimally different unsafe readings."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from common import build, read_jsonl
from icdcoder.coder import Decision
from icdcoder.languages import expand_diagnosis
from icdcoder.llm import LLMError
from icdcoder.runner import Runner


class TestAssertions(unittest.TestCase):
    def test_complete_diagnoses(self):
        for note, target in (
            ("ملاحظة تمريضية: مريضة حضرت اليوم، والانطباع الشقيقة.", "migraine"),
            ("لا يوجد سبب واضح، والانطباع هو الربو.", "asthma"),
            ("التَّشْخِيص هو الرَّبْو.", "asthma"),
            ("التشخيص النهائي: التهاب رئوي، دون تحديد المسبب.", "pneumonia"),
            ("تم تشخيص المريض بالربو.", "asthma"),
            ("أكد الفحص السريري تشخيص البهاق.", "vitiligo"),
            ("مريض حضر اليوم، والانطباع هو الصداع النصفي.", "migraine"),
            ("માઇગ્રેનનું નિદાન કર્યું.", "migraine"),
            ("દર્દીને અસ્થમા હોવાનું નિદાન થયું.", "asthma"),
            ("आज का निदान निमोनिया है।", "pneumonia"),
            ("निष्कर्ष — टाइप २ मधुमेह।", "type 2 diabetes mellitus"),
            ("जाँच में माइग्रेन दर्ज किया गया।", "migraine"),
            ("রোগ নির্ণয়ঃ হাঁপানি।", "asthma"),
            ("নিউমোনিয়া ধরা পড়েছে।", "pneumonia"),
            ("门诊诊断：肺炎。", "pneumonia"),
            ("诊断为２型糖尿病。", "type 2 diabetes mellitus"),
            ("Диагноз установлен: бронхиальная астма.", "asthma"),
            ("Основной диагноз — пневмония.", "pneumonia"),
            ("Diagnóstico de alta: neumonía.", "pneumonia"),
            ("Impresión de triaje: asma.", "asthma"),
            ("Diagnóstico de hoje é asma.", "asthma"),
            ("Diagnostic retenu ce jour : asthme.", "asthma"),
            ("निदान: मूत्र मार्ग का संक्रमण।", "urinary tract infection"),
            ("নির্ণয়: মাইগ্রেন।", "migraine"),
            ("નિદાન: તીવ્ર સાઇનસાઇટિસ.", "acute sinusitis"),
        ):
            with self.subTest(note=note):
                self.assertIn(f"Dx: {target}\n", expand_diagnosis(note))
                local = build()[2]
                self.assertEqual(
                    local.predict(note)[0], local.predict("Dx: " + target)[0]
                )

    def test_explicit_followup_qualifier(self):
        for note, expected in (
            ("निदान: डेंगू। चेतावनी के लक्षण नहीं हैं।", "dengue without warning signs"),
            ("Diagnóstico: migraña. Sin aura.", "migraine without aura"),
            ("Diagnóstico: migraña. Con aura.", "migraine with aura"),
            ("निदान: डेंगू। चेतावनी के लक्षण नहीं हैं?", "dengue"),
            ("निदान: डेंगू। परिवार में चेतावनी के लक्षण नहीं हैं।", "dengue"),
            ("Diagnóstico: migraña. Sin aura. Con aura.", "migraine"),
            ("Diagnóstico: migraña. No se sabe si tiene aura.", "migraine"),
        ):
            with self.subTest(note=note):
                self.assertIn(f"Dx: {expected}\n", expand_diagnosis(note))

    def test_keep_original_unrelated_clauses(self):
        note = "आयु ३५। निदान: टाइप २ मधुमेह।"
        self.assertIn("आयु ३५", expand_diagnosis(note))

    def test_clinician_assessments(self):
        for note, target in (
            ("Je retiens une pneumonie.", "pneumonia"),
            ("Confermo la polmonite.", "pneumonia"),
            ("Diagnóstico de hoy, neumonía.", "pneumonia"),
            ("Control por asma.", "asthma"),
            ("Revue pour sa migraine.", "migraine"),
            ("Diagnóstico de hoje: pielonefrite aguda.", "acute pyelonephritis"),
            ("Trata-se de conjuntivite.", "conjunctivitis"),
            ("Die Untersuchung bestätigt eine Lungenentzündung.", "pneumonia"),
            ("In der Sprechstunde wurde Migräne festgestellt.", "migraine"),
            ("મેલેરિયાનું નિદાન થયું છે.", "malaria"),
            ("जाँच के बाद मलेरिया का निदान किया।", "malaria"),
            ("रोगी में निमोनिया पाया गया।", "pneumonia"),
            ("تشخيص اليوم: التهاب الأنف التحسسي.", "allergic rhinitis"),
            ("ইউরিন পরীক্ষায় মূত্রনালীর সংক্রমণ ধরা পড়েছে।", "urinary tract infection"),
        ):
            with self.subTest(note=note):
                self.assertIn(f"Dx: {target}\n", expand_diagnosis(note))

    def test_do_not_erase_context(self):
        for note in (
            "Familienanamnese:\nDie Untersuchung bestätigt eine Lungenentzündung.",
            "मां:\nनिष्कर्ष — निमोनिया।",
            "مريض حضر مع أُمّه، والانطباع هو الربو.",
            "માતા:\nનિદાન: દમ.",
            "Keine Lungenentzündung festgestellt.",
            "Mutter bestätigt eine Lungenentzündung.",
            "Bei der Mutter wurde Migräne festgestellt.",
            "Si je retiens une pneumonie.",
            "Je ne retiens pas une pneumonie.",
            "No se trata de conjuntivite.",
            "Control por asma de su madre.",
            "Revue pour suspicion de migraine.",
            "Non confermo la polmonite.",
            "La madre conferma la polmonite.",
            "মায়ের পরীক্ষায় নিউমোনিয়া ধরা পড়েছে।",
            "সন্দেহ:\nনিউমোনিয়া ধরা পড়েছে।",
            "ربما:\nالتشخيص هو الربو.",
            "مريض حضر مع والدته، والانطباع هو الربو.",
            "أم المريض، والانطباع هو الربو.",
            "التاريخ العائلي، والانطباع هو الربو.",
            "تشخيص محتمل، والانطباع هو الربو.",
            "الربو مستبعد، التشخيص هو الربو.",
            "पारिवारिक इतिहास में दमा दर्ज किया गया।",
            "पूर्व में दमा दर्ज किया गया।",
            "التاريخ المرضي:\nالتشخيص هو الربو.",
            "इतिहास:\nनिष्कर्ष — दमा।",
            "الأم، والانطباع هو الربو.",
            "التشخيص هو الربو المحتمل.",
            "لم يتم تشخيص المريض بالربو.",
            "تاريخ عائلي: الربو.",
            "أكد الفحص تشخيص الربو عند والد المريض.",
            "التشخيص: الربو، وليس مؤكداً.",
            "પિતાને અસ્થમાનું નિદાન કર્યું.",
            "અસ્થમાનું નિદાન કર્યું નથી.",
            "संभावित निदान — निमोनिया।",
            "निष्कर्ष: टाइप २ मधुमेह नहीं।",
            "बहन में माइग्रेन दर्ज किया गया।",
            "माँ को निमोनिया है।",
            "মায়ের নিউমোনিয়া ধরা পড়েছে।",
            "হাঁপানি ধরা পড়েনি।",
            "家族史：门诊诊断：肺炎。",
            "既往门诊诊断：肺炎。",
            "诊断为肺炎待排。",
            "У матери основной диагноз — пневмония.",
            "Исключен диагноз: астма.",
            "Diagnóstico de alta: asma en estudio.",
            "Diagnóstico de alta: asma o neumonía.",
            "Antecedentes familiares:\nImpresión de triaje: asma.",
            "Diagnostic retenu ce jour : asthme ?",
            "Diagnóstico de hoje é asma da mãe.",
            "Dx: asthma. अंतिम निदान: निमोनिया।",
        ):
            with self.subTest(note=note):
                self.assertEqual(expand_diagnosis(note), note)


class TestBudgetOrder(unittest.TestCase):
    def test_already_queued_work_stops_when_budget_is_exhausted(self):
        coder = Mock(notes_left=1)
        runner = Runner(coder, "unused")
        runner._rows = {"test": {"codes": ["QF4Z"]}}
        runner.stopped = "budget"
        _, result = runner._work({"id": "test", "text": "unrecognised"})
        coder.decide.assert_not_called()
        self.assertEqual(result.codes, ["QF4Z"])

    def test_last_available_upgrade_goes_to_nonempty_placeholder(self):
        notes = [
            {"id": i, "text": t}
            for i, t in enumerate(("Dx: asthma.", "", "unknown", "other"))
        ]
        coder = Mock(online=True, notes_left=0)
        coder.valid.side_effect = lambda codes: codes
        coder.local.predict.side_effect = lambda t: (
            ["CA23.32"] if t == "Dx: asthma." else ["QF4Z"]
        )
        coder.client.budget.spent, coder.client.budget.calls = 0.01, 1
        coder.decide.side_effect = [Decision(["CA40.Z"], "model"), LLMError("budget")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pred.jsonl"
            summary = Runner(coder, path, workers=1).run(notes)
            rows = read_jsonl(path)
        self.assertEqual(
            [c.args[0] for c in coder.decide.call_args_list], ["unknown", "other"]
        )
        self.assertEqual([r["id"] for r in rows], [0, 1, 2, 3])
        self.assertEqual(
            [r["codes"] for r in rows], [["CA23.32"], ["QF4Z"], ["CA40.Z"], ["QF4Z"]]
        )
        self.assertEqual(summary["stopped"], "budget")
