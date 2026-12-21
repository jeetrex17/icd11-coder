"""A numerical age is not evidence of weeks of gestation."""

import unittest

from common import build


class TestGestationalWeeks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mms, _, cls.local, _ = build()

    def test_age_without_diagnosis(self):
        for note in ("miaka 35", "Mama wa miaka 35.", "32 yaşında kadın.", "miaka 50", "35", "miaka 37"):
            with self.subTest(note=note):
                self.assertEqual(self.local.predict(note), ["QF4Z"])

    def test_no_newborn_alternative_from_an_age(self):
        for note in ("Woman aged 35.", "miaka 33. Review in 2 weeks.", "Mama wa miaka 35. Utambuzi ni nimonia."):
            with self.subTest(note=note):
                self.assertFalse(any(c.startswith("KA21.") for c in self.local.predict(note)))
        self.assertEqual(self.local.predict("Mama wa miaka 35. Utambuzi ni nimonia.")[0], "CA40.Z")

    def test_week_count_belongs_to_the_number(self):
        for detail in ("32 weeks", "32wk", "32/40", "gestation: 32", "born at 32", "preterm at 32"):
            with self.subTest(detail=detail):
                hits = self.local.analyse(f"Mother aged 35. Preterm newborn, {detail}.").hits
                self.assertIn("KA21.44", hits)
                self.assertNotIn("KA21.47", hits)
        for detail in ("35 years old", "35-year-old", "35 days old", "35 y/o"):
            with self.subTest(detail=detail):
                self.assertNotIn("KA21.47", self.local.analyse(f"Preterm {detail}.").hits)

        self.assertNotIn("KA21.47", self.local.analyse("Woman aged 35 preterm delivery.").hits)

    def test_week_thresholds_and_alias(self):
        self.assertNotIn("JA60.2", self.local.analyse("miaka 22").hits)
        self.assertEqual(self.local.predict("Late vomiting of pregnancy.")[0], "JA60.2")
        self.assertIn("JA8D.0", self.local.analyse("False labour at 34 weeks.").hits)
        self.assertIn("JA8D.1", self.local.analyse("False labour at 39 weeks.").hits)
        self.assertIn("KA21.30", self.local.analyse("Extreme prematurity, born at 21 weeks.").hits)

    def test_explicit_upper_bound_is_not_a_completed_count(self):
        for code in ("KA21.30", "JA8D.0"):
            with self.subTest(code=code):
                self.assertEqual(self.local.predict(self.mms.nodes[code].title)[0], code)

    def test_partial_weeks(self):
        for duration in ("35+4 weeks", "35 4/7 weeks", "35w4d"):
            with self.subTest(duration=duration):
                note = f"Preterm baby delivered at {duration} gestation, now 2 days old."
                self.assertEqual(self.local.predict(note)[0], "KA21.47")

    def test_dose_cannot_supply_newborn_weight(self):
        for note in ("Tablet 500 mg", "Dose 1000 mg", "Tablet 1500 mg"):
            with self.subTest(note=note):
                self.assertFalse(any(c.startswith("KA21.") for c in self.local.predict(note)))
        self.assertNotIn("KA21.01", self.local.predict("Tablet 500 mg. Baby."))
        self.assertEqual(self.local.predict("Newborn 500-749 g.")[0], "KA21.01")

    def test_preterm_newborn(self):
        note = "Preterm baby born at 35 weeks gestation, now 2 days old"
        self.assertEqual(self.local.predict(note), ["KA21.47", "KA21.4Z", "JB00.Z"])
        self.assertEqual(self.local.predict("Preterm newborn.")[0], "KA21.4Z")

    def test_multilingual_preterm_notes(self):
        for note in (
            "Recién nacido prematuro de 34 semanas. Diagnóstico: prematuridad.",
            "Mtoto njiti aliyezaliwa wiki 34 za ujauzito. Utambuzi: mtoto njiti.",
            "Recém-nascido prematuro de 34 semanas.",
            "Nouveau-né prématuré de 34 semaines.",
            "समय से पहले जन्मा शिशु, गर्भकाल 34 सप्ताह।",
            "शिशु का जन्म 34 हफ्ते में हुआ।",
            "早产儿，胎龄34周",
            "خديج عمره الحملي 34 أسبوعا",
            "Недоношенный ребёнок родился на сроке 34 недели.",
            "અધૂરા મહિને જન્મેલું બાળક, ગર્ભાવધિ ૩૪ અઠવાડિયા.",
            "অকালজাত শিশু, গর্ভকাল ৩৪ সপ্তাহ।",
            "Prematüre bebek 34 haftalık doğdu.",
            "Frühgeborenes nach 34 Schwangerschaftswochen.",
            "Neonato prematuro di 34 settimane.",
            "ያለጊዜው የተወለደ ሕፃን፣ የእርግዝና ዕድሜ 34 ሳምንት።",
        ):
            with self.subTest(note=note):
                self.assertEqual(self.local.predict(note)[0], "KA21.46")

    def test_week_and_gestation_terms_in_both_orders(self):
        for number, forms in (
            ("34", "semana semanas gestación gestação semaine semaines gestation wiki ujauzito"),
            ("34", "неделя недели недель гестации"),
            ("३४", "सप्ताह हफ्ते हफ़्ते गर्भकाल"),
            ("૩૪", "અઠવાડિયા ગર્ભાવધિ"),
            ("৩৪", "সপ্তাহ গর্ভকাল"),
            ("٣٤", "أسبوع أسابيع أسبوعًا الحملي"),
            ("３４", "周 胎龄"),
            ("34", "hafta gebelik Wochen Schwangerschaft settimane gestazione ሳምንት እርግዝና"),
        ):
            for form in forms.split():
                for phrase in (f"{number} {form}", f"{form} {number}"):
                    with self.subTest(phrase=phrase):
                        self.assertIn("KA21.46", self.local.analyse("Preterm infant, " + phrase).hits)

    def test_years_do_not_supply_weeks(self):
        for age in (
            "35 años", "35 anos", "35 ans", "miaka 35", "35 лет", "32 года", "३५ साल",
            "३५ वर्ष", "૩૫ વર્ષ", "৩৫ বছর", "٣٥ سنة", "٣٥ عام", "35岁", "35 yaşında",
            "35 Jahre", "35 anni", "35 ዓመት",
        ):
            with self.subTest(age=age):
                note = f"Preterm infant, gestación: {age}. Born at 34 semanas."
                hits = self.local.analyse(note).hits
                self.assertNotIn("KA21.47", hits)
                self.assertNotIn("KA21.44", hits)
                self.assertIn("KA21.46", hits)
        hits = self.local.analyse("Mtoto njiti. Mama wa miaka 35 wiki 34 za ujauzito.").hits
        self.assertNotIn("KA21.47", hits)
        self.assertIn("KA21.46", hits)

    def test_week_context_is_local(self):
        note = "Recién nacido prematuro. Edad gestacional: 34 semanas."
        self.assertEqual(self.local.predict(note)[0], "KA21.46")
        for note in ("Nouveau-né. Douleur depuis 34 semaines.", "Newborn, aged 35 semanas.", "早产儿，胎龄34岁"):
            with self.subTest(note=note):
                hits = self.local.analyse(note).hits
                self.assertNotIn("KA21.46", hits)
                self.assertNotIn("KA21.47", hits)

    def test_pregnancy_and_duration_are_not_newborn_evidence(self):
        for note in (
            "Mujer de 28 años, embarazo de 32 semanas, presión 160/110, proteinuria. Diagnóstico: preeclampsia.",
            "Embarazo de 34 semanas.", "妊娠34周", "गर्भवती महिला, ३४ सप्ताह।",
            "Homa kwa wiki 34.", "Dolor de rodilla durante 34 semanas.",
        ):
            with self.subTest(note=note):
                self.assertFalse(any(c.startswith("KA21") for c in self.local.predict(note)))

    def test_english_controls(self):
        for note, expected in (
            ("28F, 32 weeks pregnant, BP 160/110, proteinuria 3+. Dx: pre-eclampsia.", "JA24.Z"),
            ("Woman, 35 weeks pregnant, painful contractions. Dx: preterm labour.", "JB00.Z"),
            ("Infant, 10 weeks old, cough and fever. Dx: bronchiolitis.", "CA41.Z"),
            ("Patient took paracetamol 500 mg twice daily for headache. Dx: tension-type headache.", "8A81.Z"),
            ("Preterm infant, gestational age: 36 weeks, feeding well.", "KA21.48"),
        ):
            with self.subTest(note=note):
                codes = self.local.predict(note)
                self.assertEqual(codes[0], expected)
                if not expected.startswith("KA21"):
                    self.assertFalse(any(c.startswith("KA21") for c in codes))

    def test_other_counts_and_age_cues(self):
        for note, expected in (
            ("Recién nacida prematura de 32 semanas.", "KA21.44"),
            ("Recém-nascida prematura de 36 semanas.", "KA21.48"),
            ("早产儿，胎龄３３周，母亲35岁", "KA21.45"),
            ("خديج وُلد بعد ٣٥ أسبوعًا", "KA21.47"),
            ("शिशु का जन्म ३४ हफ़्ते में हुआ।", "KA21.46"),
        ):
            with self.subTest(note=note):
                self.assertEqual(self.local.predict(note)[0], expected)
        for note in (
            "शिशु की उम्र ३४ सप्ताह है।", "শিশুর বয়স ৩৪ সপ্তাহ।", "બાળકની ઉંમર ૩૪ અઠવાડિયા.",
            "Recién nacido. Edad: 34 semanas.", "新生儿，年龄34周",
        ):
            with self.subTest(note=note):
                self.assertNotIn("KA21.46", self.local.analyse(note).hits)

    def test_localized_thresholds(self):
        for note in ("False labour before 37 semanas.", "False labour avant 37 semaines."):
            with self.subTest(note=note):
                hits = self.local.analyse(note).hits
                self.assertIn("JA8D.0", hits)
                self.assertNotIn("JA8D.1", hits)
        self.assertNotIn("KA21.31", self.local.analyse("Recién nacido de menos de 22 semanas.").hits)
        self.assertNotIn("JA8D.1", self.local.analyse("Embarazo de 37 semanas.").hits)
