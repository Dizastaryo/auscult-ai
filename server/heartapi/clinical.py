"""What a doctor would do next, as codes: the plan after a check (or after the complaints alone, without a stethoscope).

The roles are split on purpose:
- our models are the instrument: they say what the heart sounds show (the verdict card);
- Claude is the doctor in the conversation: it asks about complaints and risk factors, weighs them with the instrument's finding and
  proposes the plan (give_plan);
- this module is the safety net: from the same facts it computes the least a plan must contain (how soon, which specialist, which
  tests). Claude may ask for more or sooner, never for less or later. The plan is drawn by the app from codes, like the verdict.
The rules follow the clinical protocols of the Ministry of Health of Kazakhstan (PROTOCOLS): every rule that rests on one names it, and
the plan carries those names, so a doctor can check where each test comes from.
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


# Clinical protocols of the Ministry of Health of the Republic of Kazakhstan (approved by the Joint Commission on the quality of medical
# services; texts on diseases.medelement.com). Quoted rules are the ones the safety net follows.
PROTOCOLS = {
    "chf": {"title": "Хроническая сердечная недостаточность", "approved": "Протокол №179 от 09.02.2023",
            "url": "https://diseases.medelement.com/disease/хроническая-сердечная-недостаточность-кп-рк-2023/17546",
            "rule": "12-канальная ЭКГ всем пациентам с СН; эхокардиография — ключевое исследование; NT-proBNP"},
    "af": {"title": "Фибрилляция и трепетание предсердий", "approved": "Протокол №105 от 09.07.2020",
           "url": "https://diseases.medelement.com/disease/фибрилляция-и-трепетание-предсердий-2019/16467",
           "rule": "ЭКГ обязательно; трансторакальная ЭхоКГ всем пациентам с ФП (I, C); суточное мониторирование ЭКГ (IIa); ТТГ"},
    "ah": {"title": "Артериальная гипертензия у взрослых", "approved": "Протокол №253 от 10.06.2026",
           "url": "https://diseases.medelement.com/disease/артериальная-гипертензия-у-взрослых-кп-рк-2026/19365",
           "rule": "ЭКГ в 12 отведениях; СМАД всем пациентам; глюкоза натощак, липиды"},
    "angina": {"title": "ИБС. Стабильная стенокардия напряжения", "approved": "Протокол №18 от 30.11.2015",
               "url": "https://diseases.medelement.com/disease/ибс-стабильная-стенокардия-напряжения/14169",
               "rule": "ЭКГ и ЭхоКГ в покое всем при подозрении (IC); ЭКГ с нагрузкой; липидный профиль; глюкоза"},
    "vsd": {"title": "Дефект межжелудочковой перегородки (дети)", "approved": "Протокол №62 от 18.04.2019",
            "url": "https://diseases.medelement.com/disease/дефект-межжелудочковой-перегородки-2018/16037",
            "rule": "основной метод верификации — трансторакальная эхокардиография; ЭКГ; консультация детского кардиолога"},
    "pda": {"title": "Открытый артериальный проток (дети)", "approved": "Протокол №62 от 18.04.2019",
            "url": "https://diseases.medelement.com/disease/открытый-артериальный-проток-2018/16043",
            "rule": "основной метод верификации — трансторакальная эхокардиография; ЭКГ; консультация детского кардиолога"},
    "acs": {"title": "Острый коронарный синдром без подъёма сегмента ST", "approved": "Протокол №5 от 23.06.2016",
            "url": "https://diseases.medelement.com/disease/острый-коронарный-синдром-без-подъема-сегмента-st/14742",
            "rule": "незамедлительная транспортировка в профильный стационар; ЭКГ в первые 10 минут"},
    "syncope": {"title": "Синкопе", "approved": "Протокол №105 от 09.07.2020",
                "url": "https://diseases.medelement.com/disease/синкопе-2018/16468",
                "rule": "ЭКГ покоя; холтеровское мониторирование; СМАД; консультация кардиолога при кардиогенном генезе"},
}

# An "unclear" answer is handled as screening programmes handle an inconclusive test: repeat, then refer if it stays inconclusive
# (pulse oximetry screening for critical heart defects in newborns: Kemper et al., Pediatrics 2011, endorsed by the AAP; newborn hearing
# screening alike). Most unclear answers are poor recordings that a careful repeat resolves; a borderline sound stays unclear and goes to
# the doctor. With complaints or risk factors there is no repeat: the doctor at once.
REPEAT_DAYS = 30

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
        self.basis: list[str] = []          # keys of PROTOCOLS the rules that fired rest on

    def at_least(self, urgency: Urgency, specialist: Specialist | None, *tests: Test, basis: tuple[str, ...] = ()) -> None:
        if URGENCY_ORDER.index(urgency) > URGENCY_ORDER.index(self.urgency):
            self.urgency = urgency
        if specialist and (self.specialist is None or SPECIALIST_RANK[specialist] > SPECIALIST_RANK[self.specialist]):
            self.specialist = specialist
        self.tests += [t for t in tests if t not in self.tests]
        self.basis += [b for b in basis if b not in self.basis]


def need(child: bool, result: dict | None, symptoms: list[str], risks: list[str], repeated_unclear: bool = False) -> Need:
    """result: the brief of the latest analysis in the chat (chats.brief), or None when there was no recording. repeated_unclear: this
    person already had an unclear answer within REPEAT_DAYS before this one."""
    n = Need()
    sym = {Symptom(s) for s in symptoms}
    risk = {RiskFactor(r) for r in risks}
    doctor = Specialist.pediatric_cardiologist if child else Specialist.cardiologist
    first = Specialist.pediatrician if child else Specialist.therapist
    if sym & URGENT:
        n.at_least(Urgency.now, Specialist.emergency, basis=("acs",) if Symptom.chest_pain in sym else ())
        return n
    if result:
        v = result.get("verdict")
        # unclear: the doctor within weeks if it is the second one, or with complaints or risk factors; the first one without them is
        # repeated (the assistant asks for a careful re-recording) and stays at the next planned visit meanwhile
        persistent = repeated_unclear or bool(symptoms) or bool(risks)
        if child:
            if v == "signs":
                n.at_least(Urgency.weeks, doctor, Test.echo, Test.ecg, basis=("vsd", "pda"))
            elif v == "unclear":
                n.at_least(Urgency.weeks if persistent else Urgency.routine, first)
        else:
            a = result.get("adult") or {}
            if a.get("pumping_function") == "signs":
                n.at_least(Urgency.days, doctor, Test.echo, Test.ecg, Test.nt_probnp, basis=("chf",))
            if a.get("rhythm") == "irregular":
                n.at_least(Urgency.days, doctor, Test.ecg, Test.holter, Test.echo, Test.thyroid, basis=("af",))
            if a.get("pulse_flag") in ("slow", "fast"):
                n.at_least(Urgency.weeks, first, Test.ecg)
            if v == "unclear":
                if persistent:
                    n.at_least(Urgency.weeks, first, Test.ecg)
                else:
                    n.at_least(Urgency.routine, first)
    # complaints count even when the sound is clean: a recording cannot show everything
    if child:
        if sym & {Symptom.poor_feeding_or_growth, Symptom.fatigue, Symptom.frequent_infections, Symptom.breathlessness_on_exertion,
                  Symptom.swelling}:
            n.at_least(Urgency.weeks, doctor, Test.echo, basis=("vsd", "pda"))
        if sym & {Symptom.palpitations, Symptom.dizziness, Symptom.chest_pain_on_exertion}:
            n.at_least(Urgency.weeks, doctor, Test.ecg, Test.holter)
        if risk & {RiskFactor.genetic_syndrome, RiskFactor.family_heart_disease, RiskFactor.family_sudden_death}:
            n.at_least(Urgency.routine, doctor, Test.echo, Test.ecg)
        return n
    if Symptom.chest_pain_on_exertion in sym:
        n.at_least(Urgency.days, doctor, Test.ecg, Test.echo, Test.stress_test, Test.lipids, Test.glucose, basis=("angina",))
    if sym & {Symptom.breathlessness_on_exertion, Symptom.swelling}:
        n.at_least(Urgency.weeks, doctor, Test.ecg, Test.echo, Test.nt_probnp, Test.blood_count, basis=("chf",))
    if Symptom.palpitations in sym:
        n.at_least(Urgency.weeks, doctor, Test.ecg, Test.holter, Test.thyroid, basis=("af",))
    if Symptom.dizziness in sym:
        n.at_least(Urgency.weeks, first, Test.ecg, Test.holter, Test.bp_monitoring, basis=("syncope",))
    if Symptom.fatigue in sym:
        n.at_least(Urgency.weeks, first, Test.ecg, Test.blood_count, Test.thyroid)
    if RiskFactor.family_sudden_death in risk:
        n.at_least(Urgency.weeks, doctor, Test.ecg, Test.echo)
    if risk & {RiskFactor.hypertension, RiskFactor.diabetes, RiskFactor.smoking, RiskFactor.high_cholesterol, RiskFactor.heart_disease}:
        n.at_least(Urgency.routine, first, Test.ecg, Test.lipids, Test.glucose)
    if RiskFactor.hypertension in risk:
        n.at_least(Urgency.routine, first, Test.bp_monitoring, basis=("ah",))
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
    basis = [{"title": PROTOCOLS[k]["title"], "approved": PROTOCOLS[k]["approved"], "url": PROTOCOLS[k]["url"]} for k in n.basis]
    return {"urgency": urgency.value, "specialist": specialist.value, "tests": tests, "summary": (proposed.get("summary") or "").strip()[:400],
            "basis": basis, "raised": {"urgency": raised, "tests": [t.value for t in added]}}
