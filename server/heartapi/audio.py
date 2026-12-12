"""Decoding and hard quality checks. Only what is certainly unusable is rejected; doubtful cases are left to the models."""
import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from cardio import dsp
from cardio.config import SAMPLE_RATE
from cardio.rhythm import sound_rhythm

from .i18n import t
from .schemas import Quality

MIN_SECONDS, MAX_SECONDS = 5.0, 120.0
MIN_RATE = 2000
# Measured on 2200 training recordings: strength < 0.1 in 1% of children and adults, 7% of those a cardiologist could not judge;
# a stricter limit drops 3-13% of usable recordings and, worse, people with arrhythmia. So a weak rhythm is reported, never rejected.
WEAK_RHYTHM = 0.1


class AudioError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class Decoded:
    signal: np.ndarray          # conditioned, SAMPLE_RATE
    duration: float
    rate: int
    quality: list[Quality]

    @property
    def usable(self) -> bool:
        return not {Quality.too_short, Quality.silent, Quality.clipped} & set(self.quality)


def decode(data: bytes) -> Decoded:
    try:
        x, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:  # soundfile raises several types for broken or unknown files
        raise AudioError("unreadable_audio", "Файл не похож на аудиозапись WAV или FLAC.") from e
    if rate < MIN_RATE:
        raise AudioError("sample_rate_too_low", t("Частота записи {rate} Гц, нужно не меньше {min} Гц.", rate=rate, min=MIN_RATE))
    x = x.mean(axis=1)
    duration = len(x) / rate
    if duration > MAX_SECONDS:
        raise AudioError("too_long", t("Запись длиннее {n} секунд.", n=f"{MAX_SECONDS:.0f}"))
    if not np.isfinite(x).all():
        raise AudioError("unreadable_audio", "В записи есть повреждённые значения.")
    quality = []
    if duration < MIN_SECONDS:
        quality.append(Quality.too_short)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak < 1e-4 or float(x.std()) < 1e-5:
        quality.append(Quality.silent)
    elif float((np.abs(x) >= 0.999 * peak).mean()) > 0.05 and peak >= 0.99:
        quality.append(Quality.clipped)
    signal = dsp.condition(x, rate) if len(x) else np.zeros(0, np.float32)
    if not quality and sound_rhythm(signal, SAMPLE_RATE)["strength"] < WEAK_RHYTHM:
        quality.append(Quality.weak_rhythm)
    return Decoded(signal, duration, rate, quality or [Quality.ok])
