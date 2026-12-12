"""The questions whose answers become codes: complaints, risk factors and the clarifications that decide whether a symptom is urgent.
They are asked with fixed words, checked once in Russian and in Kazakh, never translated on the fly: a garbled option ("Кудай немесе
көкте ауру") could hide chest pain. Claude chooses which question to ask (the tool ask); the server writes it.

Each option says what it means for the codes (schemas.Symptom, clinical.RiskFactor), so Claude maps the answer without guessing.
"""
NONE_RU, NONE_KK = "Ничего из этого", "Ешқайсысы"


def opt(ru: str, kk: str, means: str) -> dict:
    return {"ru": ru, "kk": kk, "means": means}


BREATH = opt("Одышка", "Ентігу", "breathlessness: clarify with ask(breathlessness)")
FAINT = opt("Обмороки", "Талып қалады", "fainting: clarify with ask(fainting)")

QUESTIONS = {
    "complaints_adult": {
        "ru": "Что из этого беспокоит?", "kk": "Мыналардың қайсысы мазалайды?", "multiple": True,
        "options": [
            opt("Боль или давление в груди", "Кеудедегі ауырсыну немесе қысылу", "chest pain: clarify with ask(chest_pain)"),
            BREATH,
            opt("Сердцебиение или перебои", "Жүрек қағуы немесе іркіліп соғуы", "palpitations"),
            opt("Отёки ног", "Аяқтың ісінуі", "swelling"),
            opt("Головокружение или обмороки", "Бас айналу немесе талып қалу", "dizziness or fainting: clarify with ask(fainting)"),
            opt("Быстрая утомляемость", "Тез шаршау", "fatigue"),
        ]},
    # 7 to 17 years: they can tell about the chest and the heartbeat themselves
    "complaints_child": {
        "ru": "Что из этого замечали у ребёнка?", "kk": "Балада мыналардың қайсысын байқадыңыз?", "multiple": True,
        "options": [
            opt("Быстро устаёт или потеет при нагрузке", "Жүктемеде тез шаршайды немесе терлейді", "fatigue"),
            BREATH,
            opt("Боль в груди", "Кеудесі ауырады", "chest pain: clarify with ask(chest_pain)"),
            opt("Сердцебиение или перебои", "Жүрек қағуы немесе іркіліп соғуы", "palpitations"),
            FAINT,
            opt("Синеют губы или кожа", "Ерні немесе терісі көгереді", "blue_lips (urgent)"),
            opt("Частые бронхиты или пневмонии", "Жиі бронхит немесе өкпе қабынуымен ауырады", "frequent_infections"),
        ]},
    # 3 months to 6 years: what parents see
    "complaints_young_child": {
        "ru": "Что из этого замечали у ребёнка?", "kk": "Балада мыналардың қайсысын байқадыңыз?", "multiple": True,
        "options": [
            opt("Устаёт или потеет при кормлении или игре", "Тамақтанғанда не ойнағанда шаршайды немесе терлейді", "fatigue"),
            opt("Плохо ест или набирает вес", "Нашар тамақтанады немесе салмақ қоспайды", "poor_feeding_or_growth"),
            opt("Частые бронхиты или пневмонии", "Жиі бронхит немесе өкпе қабынуымен ауырады", "frequent_infections"),
            BREATH,
            opt("Синеют губы или кожа", "Ерні немесе терісі көгереді", "blue_lips (urgent)"),
            FAINT,
        ]},
    "risk_factors_adult": {
        "ru": "Есть ли что-то из этого?", "kk": "Мыналардың бірі бар ма?", "multiple": True,
        "options": [
            opt("Повышенное давление", "Қан қысымы жоғары", "hypertension"),
            opt("Диабет", "Қант диабеті", "diabetes"),
            opt("Курение", "Темекі шегу", "smoking"),
            opt("Высокий холестерин", "Холестерин жоғары", "high_cholesterol"),
            opt("Болезни сердца: инфаркт, операция, порок", "Жүрек ауруы: инфаркт, ота, ақау", "heart_disease"),
            opt("Внезапная смерть родственника до 50 лет", "Туысы 50 жасқа дейін кенеттен қайтыс болған", "family_sudden_death"),
        ]},
    "risk_factors_child": {
        "ru": "Есть ли что-то из этого у ребёнка?", "kk": "Балада мыналардың бірі бар ма?", "multiple": True,
        "options": [
            opt("Родился недоношенным", "Шала туылған", "prematurity"),
            opt("Порок сердца у родных", "Туыстарында жүрек ақауы бар", "family_heart_disease"),
            opt("Генетический синдром, например Дауна", "Генетикалық синдром, мысалы Даун синдромы", "genetic_syndrome"),
        ]},
    "chest_pain": {
        "ru": "Когда бывает боль в груди?", "kk": "Кеуде қашан ауырады?", "multiple": False,
        "options": [
            opt("При нагрузке, в покое проходит", "Жүктеме кезінде, тыныштықта басылады", "chest_pain_on_exertion"),
            opt("В покое или сейчас, дольше 15 минут", "Тыныштықта немесе қазір, 15 минуттан ұзақ", "chest_pain (urgent)"),
            opt("Коротко колет, с нагрузкой не связано", "Қысқа шаншиды, жүктемеге байланысты емес",
                "no code: sharp short pain unrelated to effort; put it in the summary"),
        ]},
    "breathlessness": {
        "ru": "Когда бывает одышка?", "kk": "Ентігу қашан болады?", "multiple": False,
        "options": [
            opt("При нагрузке", "Жүктеме кезінде", "breathlessness_on_exertion"),
            opt("И в покое тоже", "Тыныштықта да", "severe_breathlessness (urgent)"),
        ]},
    "fainting": {
        "ru": "Была ли потеря сознания?", "kk": "Есінен танып қалған кезі болды ма?", "multiple": False,
        "options": [
            opt("Да, была", "Иә, болды", "fainting (urgent)"),
            opt("Нет, только головокружение", "Жоқ, тек бас айналады", "dizziness"),
        ]},
}

TOPICS = ["complaints", "risk_factors", "chest_pain", "breathlessness", "fainting"]


def pick(topic: str, months: int | None) -> str:
    """The question of a topic for an age: the complaints of a toddler are not those of an adult. Unknown age: an adult's."""
    if topic not in ("complaints", "risk_factors"):
        return topic
    if months is None or months >= 18 * 12:
        return f"{topic}_adult"
    if topic == "risk_factors":
        return "risk_factors_child"
    return "complaints_child" if months >= 7 * 12 else "complaints_young_child"


def build(topic: str, months: int | None, language: str) -> tuple[str, list[str], bool, list[dict]]:
    """(question, button labels, several allowed, what each label means for the codes)."""
    q = QUESTIONS[pick(topic, months)]
    kk = language == "kk"
    labels = [o["kk" if kk else "ru"] for o in q["options"]]
    means = [{"label": label, "means": o["means"]} for label, o in zip(labels, q["options"])]
    if q["multiple"]:                                   # a way out, always last
        labels.append(NONE_KK if kk else NONE_RU)
        means.append({"label": labels[-1], "means": "none of these"})
    return q["kk" if kk else "ru"], labels, q["multiple"], means

