"""Family members: age from birth year and month, which model answers, Russian age words."""
from datetime import date

from .analysis import ADULT_FROM_YEARS, CHILD_FROM_MONTHS, RELIABLE_ADULT_FROM, LIMITED_CHILD_FROM
from .db import Person

RELATIONS = ("self", "child", "other")


def age_months(birth_year: int, birth_month: int | None, today: date | None = None) -> int:
    """An unknown month counts as July: half a year of error at most, allowed only from 2 years on."""
    today = today or date.today()
    return (today.year - birth_year) * 12 + today.month - (birth_month or 7)


def person_age(p: Person, today: date | None = None) -> int:
    return age_months(p.birth_year, p.birth_month, today)


def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


from .i18n import plural as words_for, t  # noqa: E402


def age_words(months: int) -> str:
    if months < 0:
        return t("ещё не родился")
    if months < 24:
        return f"{months} {words_for(months, 'месяц', 'месяца', 'месяцев')}"
    y = months // 12
    return f"{y} {words_for(y, 'год', 'года', 'лет')}"


def model_for(months: int) -> dict:
    """What the app shows next to a person and what the assistant is told: which model, and how sure it can be at this age."""
    years = months / 12
    if months < CHILD_FROM_MONTHS:
        return {"branch": None, "model": t("нет"), "note": t("до 3 месяцев проверка не проводится")}
    if years < ADULT_FROM_YEARS:
        return {"branch": "child", "model": t("детская"), "reliability": "limited" if years >= LIMITED_CHILD_FROM else "normal"}
    return {"branch": "adult", "model": t("взрослая"), "reliability": "limited" if years < RELIABLE_ADULT_FROM else "normal"}


def validate(birth_year: int, birth_month: int | None, today: date | None = None) -> str | None:
    """None if fine, otherwise the reason in Russian."""
    today = today or date.today()
    if birth_month is not None and not 1 <= birth_month <= 12:
        return "Месяц рождения должен быть от 1 до 12."
    if not today.year - 120 <= birth_year <= today.year:
        return "Год рождения выглядит неверно."
    months = age_months(birth_year, birth_month, today)
    if birth_month is not None and months < 0:
        return "Дата рождения в будущем."
    if birth_month is None and today.year - birth_year < 3:
        return "Для детей младше трёх лет нужен и месяц рождения: от него зависит, можно ли проверять."
    return None


def public(p: Person, today: date | None = None) -> dict:
    m = person_age(p, today)
    return {"id": p.id, "name": p.name, "relation": p.relation, "birth_year": p.birth_year, "birth_month": p.birth_month,
            "age_months": m, "age": age_words(m), **model_for(m)}
