"""One analysis: age routing, checks of the files, the models, the answer. Used by the bare model API and by the chat."""
import asyncio
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .audio import MAX_SECONDS, MIN_SECONDS, AudioError, Decoded, decode
from .i18n import t
from .engine import Engine
from .schemas import URGENT, AdultResult, Analysis, Branch, ChildResult, Pump, Quality, Recording, Reliability, Site, Symptom, Zone

MAX_FILES, MAX_BYTES = 4, 12 * 2 ** 20
CHILD_FROM_MONTHS, ADULT_FROM_YEARS, LIMITED_CHILD_FROM, RELIABLE_ADULT_FROM = 3, 18, 15, 40
MAX_WAITING = 4             # analyses run one at a time (CPU bound); beyond this queue the client is asked to retry
ENVELOPE = 400              # points per recording kept for drawing the result screen


class Refusal(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def route(age_months: int) -> tuple[Branch, Reliability]:
    """3 months .. 17 years: children's model; 18+: adults'. Ages with little training data are answered, marked as limited."""
    years = age_months / 12
    if age_months < CHILD_FROM_MONTHS:
        raise Refusal(422, "age_not_supported", "До 3 месяцев анализ не проводится: у новорождённых другие правила обследования.")
    if years < ADULT_FROM_YEARS:
        return Branch.child, Reliability.limited if years >= LIMITED_CHILD_FROM else Reliability.normal
    return Branch.adult, Reliability.limited if years < RELIABLE_ADULT_FROM else Reliability.normal


def parse_list(text: str, kind, what: str) -> list:
    try:
        return [kind(s.strip()) for s in text.split(",") if s.strip()]
    except ValueError as e:
        raise Refusal(422, "bad_value", t("Неизвестное значение в поле {what}: {e}", what=what, e=e)) from e


def envelope(signal: np.ndarray, n: int = ENVELOPE) -> list[float]:
    """Loudness over time, 0..1, for the waveform on the result screen. Too coarse to play back or to identify anybody."""
    if len(signal) < n:
        return [0.0] * n
    parts = np.array_split(np.abs(signal), n)
    v = np.array([float(np.sqrt(np.mean(p.astype(np.float64) ** 2))) for p in parts])
    top = float(np.percentile(v, 99)) or 1.0
    return [round(float(x), 3) for x in np.clip(v / top, 0, 1)]


def judged_for_age(adult: AdultResult, years: float) -> AdultResult:
    """What the adult models may say to a person under RELIABLE_ADULT_FROM. They learnt from patients of about 60. Tested on 50 healthy
    volunteers of 22.7 +- 2 years (HSBP-DB, ml/docs/adult_valve.md) they alarmed 18-22% with a reduced pumping function and 10-22% with an
    irregular rhythm, far above the promised 10%, and a reduced ejection fraction is very rare at that age. So:
    - the pumping function is not judged by the sound at all; complaints and risk factors still lead to a doctor (clinical.need);
    - an uneven rhythm is "unclear", not "irregular": breathing changes the rhythm of a young heart, which a sound alone cannot tell from
      an arrhythmia. It is recorded again, and a second unclear answer or complaints lead to an ECG."""
    if years >= RELIABLE_ADULT_FROM:
        return adult
    rhythm = adult.rhythm if adult.rhythm.verdict != "irregular" else adult.rhythm.model_copy(update={"verdict": "unclear"})
    return adult.model_copy(update={"pump": Pump(verdict=Zone.not_available, reason="under_40"), "rhythm": rhythm})


def overall(a: Analysis) -> str:
    """One word for the history dot and the admin lists: urgent | signs | unclear | no_signs."""
    if a.urgent:
        return "urgent"
    if a.child is not None:
        return a.child.verdict.value if a.child.verdict != Zone.not_available else "unclear"
    r = a.adult
    if r.pump.verdict == Zone.signs or r.rhythm.verdict == "irregular":
        return "signs"
    if r.pump.verdict == Zone.unclear or r.rhythm.verdict == "unclear" or r.pulse.flag:
        return "unclear"
    return "no_signs"


@dataclass
class Outcome:
    analysis: Analysis
    decoded: list[Decoded]
    envelopes: list[list[float]]


class Analyzer:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.gate = asyncio.Semaphore(1)
        self.waiting = 0

    @property
    def busy(self) -> int:
        return self.waiting

    async def run(self, age_months: int, files: list[bytes], sites: list[Site | None], symptoms: list[Symptom]) -> Outcome:
        """sites: one per file (None where the point is not known), or empty when no point is known at all."""
        started = time.perf_counter()
        branch, reliability = route(age_months)
        if not 1 <= len(files) <= MAX_FILES:
            raise Refusal(422, "file_count", t("Нужно от 1 до {n} записей.", n=MAX_FILES))
        if sites and len(sites) != len(files):
            raise Refusal(422, "sites_mismatch", "Укажите точку выслушивания для каждой записи или ни для одной.")
        named = [x for x in sites if x is not None]
        if len(set(named)) != len(named):
            raise Refusal(422, "sites_repeated", "Каждая точка выслушивания может быть только один раз.")
        symptoms = sorted(set(symptoms), key=lambda s: s.value)
        e = self.engine
        if (e.children if branch == Branch.child else e.rhythm) is None:
            raise Refusal(503, "model_not_loaded", "Модель для этого возраста сейчас недоступна.")
        decoded = []
        for data in files:
            if len(data) > MAX_BYTES:
                raise Refusal(413, "file_too_large", t("Файл больше {n} МБ.", n=MAX_BYTES // 2 ** 20))
            try:
                decoded.append(await asyncio.to_thread(decode, data))
            except AudioError as err:
                raise Refusal(422, err.code, err.message) from err
        usable = {f"r{i}": d.signal for i, d in enumerate(decoded) if d.usable}
        if not usable:
            if all(Quality.not_heart in d.quality for d in decoded):
                raise Refusal(422, "not_heart", "Это не похоже на запись сердца: не слышно ударов сердца. Приложите стетоскоп к груди и "
                                                "запишите 20–30 секунд в тишине.")
            raise Refusal(422, "no_usable_recording", "Ни одна запись не подходит: слишком короткая, тихая, перегруженная или не похожа "
                                                      "на звук сердца. Запишите заново.")

        if self.waiting >= MAX_WAITING:
            raise Refusal(503, "busy", "Сервер занят, повторите через минуту.")
        self.waiting += 1
        try:
            async with self.gate:
                child: ChildResult | None = None
                adult: AdultResult | None = None
                attention: dict[str, list[float]] = {}
                heard = None
                if branch == Branch.child:
                    child, attention = await asyncio.to_thread(e.child, usable)
                else:
                    adult = judged_for_age(await asyncio.to_thread(e.adult, usable), age_months / 12)
                if e.auscultation is not None:        # beats, pulse, the murmur's loudness (children) and how clean each recording is
                    heard = await asyncio.to_thread(e.auscultation, usable, branch == Branch.child)
        finally:
            self.waiting -= 1
        cycles = (heard or {}).pop("cycles", None) or {}        # they belong to the recordings

        recordings = [Recording(site=sites[i] if sites else None, duration_s=round(d.duration, 1), sample_rate=d.rate,
                                quality=d.quality, used=d.usable, attention=attention.get(f"r{i}", []),
                                clarity=((heard or {}).get("clarity") or {}).get(f"r{i}"), cycle=cycles.get(f"r{i}"))
                      for i, d in enumerate(decoded)]
        urgent = [s for s in symptoms if s in URGENT]
        answer = Analysis(id=uuid.uuid4().hex, created_at=datetime.now(timezone.utc), models=e.versions(), branch=branch,
                          age_years=round(age_months / 12, 1), reliability=reliability, urgent=bool(urgent), urgent_reasons=urgent, symptoms=symptoms,
                          recordings=recordings, child=child, adult=adult, heard=heard, seconds=round(time.perf_counter() - started, 2),
                          recording_quality=(heard or {}).get("recording_quality"))
        return Outcome(answer, decoded, [envelope(d.signal) for d in decoded])


LIMITS = {"files": MAX_FILES, "megabytes_per_file": MAX_BYTES // 2 ** 20, "seconds": [MIN_SECONDS, MAX_SECONDS]}
