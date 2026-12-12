"""What a doctor would do next, as codes: the plan after a check (or after the complaints alone, without a stethoscope).

The roles are split on purpose:
- our models are the instrument: they say what the heart sounds show (the verdict card);
- Claude is the doctor in the conversation: it asks about complaints and risk factors, weighs them with the instrument's finding and
  proposes the plan (give_plan);
- this module is the safety net: from the same facts it computes the least a plan must contain (how soon, which specialist, which
  tests). Claude may ask for more or sooner, never for less or later. The plan is drawn by the app from codes, like the verdict.
"""
from enum import Enum

from .i18n import t as tr
from .schemas import URGENT, Symptom


class RiskFactor(str, Enum):
    hypertension = "hypertension"
    diabetes = "diabetes"
    smoking = "smoking"
    high_cholesterol = "high_cholesterol"
    heart_disease = "heart_disease"                  # a heart attack, heart surgery, a known defect or heart failure
    family_sudden_death = "family_sudden_death"      # a relative died suddenly before 50
    family_heart_disease = "family_heart_disease"    # defects or cardiomyopathy in the family
    prematurity = "prematurity"                      # children: born before 37 weeks
    genetic_syndrome = "genetic_syndrome"            # children: Down syndrome and others that come with defects


class Urgency(str, Enum):
    routine = "routine"      # at the next planned visit
    weeks = "weeks"          # within 2-4 weeks
    days = "days"            # within a few days
    now = "now"              # emergency services now


class Specialist(str, Enum):
    pediatrician = "pediatrician"
    pediatric_cardiologist = "pediatric_cardiologist"
    therapist = "therapist"
    cardiologist = "cardiologist"
    emergency = "emergency"


class Test(str, Enum):
    echo = "echo"                    # heart ultrasound
    ecg = "ecg"
    holter = "holter"                # 24-hour ECG
    bp_monitoring = "bp_monitoring"  # 24-hour blood pressure
    stress_test = "stress_test"
    blood_count = "blood_count"
    nt_probnp = "nt_probnp"
    lipids = "lipids"
    glucose = "glucose"
    thyroid = "thyroid"
    electrolytes = "electrolytes"
    pulse_oximetry = "pulse_oximetry"


URGENCY_ORDER = list(Urgency)
SPECIALIST_RANK = {Specialist.pediatrician: 1, Specialist.therapist: 1, Specialist.pediatric_cardiologist: 2, Specialist.cardiologist: 2,
                   Specialist.emergency: 3}

# Why a test is in the plan when the safety net put it there (Claude writes its own reasons for what it adds).
WHY = {
    Test.echo: "увидеть строение сердца, клапаны и насосную функцию",
    Test.ecg: "проверить ритм и проводимость",
    Test.holter: "поймать перебои, которых нет в момент осмотра",
    Test.bp_monitoring: "понять, как ведёт себя давление за сутки",
    Test.stress_test: "проверить, хватает ли сердцу крови при нагрузке",
    Test.blood_count: "исключить анемию: она тоже даёт одышку и слабость",
    Test.nt_probnp: "анализ крови на нагрузку на сердце",
    Test.lipids: "оценить холестерин: главный фактор риска сосудов",
    Test.glucose: "исключить диабет",
    Test.thyroid: "щитовидная железа часто вызывает сердцебиение",
    Test.electrolytes: "калий и магний влияют на ритм",
    Test.pulse_oximetry: "проверить насыщение крови кислородом",
}


class Need:
    """The least the plan must contain."""

    def __init__(self):
        self.urgency = Urgency.routine
        self.specialist: Specialist | None = None
        self.tests: list[Test] = []

    def at_least(self, urgency: Urgency, specialist: Specialist | None, *tests: Test) -> None:
        if URGENCY_ORDER.index(urgency) > URGENCY_ORDER.index(self.urgency):
            self.urgency = urgency
        if specialist and (self.specialist is None or SPECIALIST_RANK[specialist] > SPECIALIST_RANK[self.specialist]):
            self.specialist = specialist
        self.tests += [t for t in tests if t not in self.tests]


def need(child: bool, result: dict | None, symptoms: list[str], risks: list[str]) -> Need:
    """result: the brief of the latest analysis in the chat (chats.brief), or None when there was no recording."""
    n = Need()
    sym = {Symptom(s) for s in symptoms}
    risk = {RiskFactor(r) for r in risks}
    doctor = Specialist.pediatric_cardiologist if child else Specialist.cardiologist
    first = Specialist.pediatrician if child else Specialist.therapist
    if sym & URGENT:
        n.at_least(Urgency.now, Specialist.emergency)
        return n
    if result:
        v = result.get("verdict")
        if child:
            if v == "signs":
                n.at_least(Urgency.weeks, doctor, Test.echo, Test.ecg)
            elif v == "unclear":
                n.at_least(Urgency.weeks, first)
        else:
            a = result.get("adult") or {}
            if a.get("pumping_function") == "signs":
                n.at_least(Urgency.days, doctor, Test.echo, Test.ecg, Test.nt_probnp)
            if a.get("rhythm") == "irregular":
                n.at_least(Urgency.days, doctor, Test.ecg, Test.holter)
            if a.get("pulse_flag") in ("slow", "fast"):
                n.at_least(Urgency.weeks, first, Test.ecg)
            if v == "unclear":
                n.at_least(Urgency.weeks, first, Test.ecg)
    # complaints count even when the sound is clean: a recording cannot show everything
    if child:
        if sym & {Symptom.poor_feeding_or_growth, Symptom.fatigue, Symptom.frequent_infections, Symptom.breathlessness_on_exertion,
                  Symptom.swelling}:
            n.at_least(Urgency.weeks, doctor, Test.echo)
        if sym & {Symptom.palpitations, Symptom.dizziness, Symptom.chest_pain_on_exertion}:
            n.at_least(Urgency.weeks, doctor, Test.ecg, Test.holter)
        if risk & {RiskFactor.genetic_syndrome, RiskFactor.family_heart_disease, RiskFactor.family_sudden_death}:
            n.at_least(Urgency.routine, doctor, Test.echo, Test.ecg)
        return n
    if Symptom.chest_pain_on_exertion in sym:
        n.at_least(Urgency.days, doctor, Test.ecg, Test.stress_test, Test.lipids)
    if sym & {Symptom.breathlessness_on_exertion, Symptom.swelling}:
        n.at_least(Urgency.weeks, doctor, Test.ecg, Test.echo, Test.nt_probnp, Test.blood_count)
    if Symptom.palpitations in sym:
        n.at_least(Urgency.weeks, doctor, Test.ecg, Test.holter, Test.thyroid)
    if Symptom.dizziness in sym:
        n.at_least(Urgency.weeks, first, Test.ecg, Test.holter, Test.bp_monitoring)
    if Symptom.fatigue in sym:
        n.at_least(Urgency.weeks, first, Test.ecg, Test.blood_count, Test.thyroid)
    if RiskFactor.family_sudden_death in risk:
        n.at_least(Urgency.weeks, doctor, Test.ecg, Test.echo)
    if risk & {RiskFactor.hypertension, RiskFactor.diabetes, RiskFactor.smoking, RiskFactor.high_cholesterol, RiskFactor.heart_disease}:
        n.at_least(Urgency.routine, first, Test.ecg, Test.lipids, Test.glucose)
    return n


def merge(proposed: dict, n: Need, child: bool) -> dict:
    """Claude's plan, raised to the safety net where it falls short. The answer tells Claude what was added, so its words match the card."""
    urgency = Urgency(proposed["urgency"])
    raised = URGENCY_ORDER.index(n.urgency) > URGENCY_ORDER.index(urgency)
    if raised:
        urgency = n.urgency
    specialist = Specialist(proposed["specialist"])
    if child and specialist in (Specialist.therapist, Specialist.cardiologist):          # the right door for the age
        specialist = {Specialist.therapist: Specialist.pediatrician, Specialist.cardiologist: Specialist.pediatric_cardiologist}[specialist]
    if not child and specialist in (Specialist.pediatrician, Specialist.pediatric_cardiologist):
        specialist = {Specialist.pediatrician: Specialist.therapist, Specialist.pediatric_cardiologist: Specialist.cardiologist}[specialist]
    if n.specialist and SPECIALIST_RANK[n.specialist] > SPECIALIST_RANK[specialist]:
        specialist = n.specialist
    tests, seen = [], set()
    for item in proposed.get("tests", []):
        code = Test(item["code"])
        if code not in seen:
            seen.add(code)
            tests.append({"code": code.value, "why": (item.get("why") or tr(WHY[code])).strip()[:120]})
    added = [t for t in n.tests if t not in seen]
    tests += [{"code": x.value, "why": tr(WHY[x])} for x in added]
    if urgency == Urgency.now:
        specialist, tests = Specialist.emergency, []
    return {"urgency": urgency.value, "specialist": specialist.value, "tests": tests, "summary": (proposed.get("summary") or "").strip()[:400],
            "raised": {"urgency": raised, "tests": [t.value for t in added]}}
