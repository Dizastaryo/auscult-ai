"""Reading a recording and the hard checks before the models. Only what is certainly unusable is rejected; doubtful cases are left to the
models.

Formats: what libsndfile reads (WAV, FLAC, MP3, OGG/Opus, AIFF, CAF), and through FFmpeg (PyAV) the containers phones and stethoscope
apps write (M4A/MP4/MOV, 3GP, AAC, AMR, WebM), only those, and only their sound. A lossy format is analysed with a warning: compression
can take away the quiet low sounds the heart makes.

Is it a heart at all: two rules, measured with decode() itself on 11 153 heart recordings of all the datasets (children, adults,
arrhythmia, noisy wards, recordings a cardiologist could not judge) and 246 other sounds (200 everyday sounds of 50 kinds from ESC-50,
speech of six people and three synthetic voices, music, tones, hum, noise). Both work in the band the models hear (25-400 Hz at 2000 Hz).
- A pitch: voice, singing, music, a tone, an animal repeat their waveform at 90-400 Hz; heart sounds are thuds and clicks that do not.
  The median YIN aperiodicity of the loudest frames below 0.5: all the speech and the tones above 90 Hz, 25 of 10 637 good heart
  recordings (0.24%).
- No beats: noise, hum, an engine go on all the time. In the band of S1 and S2 (25-120 Hz) the loudest moments stand out of the median
  less than 2.2 times, or the sound is there more than 75% of the time: 3 of the 10 637 (0.03%).
Together: 0.26% of good heart recordings turned away, 5% of the poor ones, none of the 264 with arrhythmia on the ECG; the same heart
recordings re-encoded as M4A, MP3 or Opus: 0.7-1%. Turned away: all the speech, music, tones, hum and noise, and 57% of the everyday
sounds (every pitched one: a cat, a siren, bells, a crying baby). What gets through are short knocks and bursts with pauses between
them (steps, claps, typing, thunder, breathing, waves): nobody sends these as a stethoscope recording, and the verdict names the file
it came from. Reproduce: python server/tools/heart_check.py
"""
import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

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

PITCHED = 0.5            # median YIN aperiodicity of the loud frames below this: the sound has a pitch
FLAT = 2.2               # loud moments of the 25-120 Hz band stand out of its median less than this: no beats
STEADY = 0.75            # the 25-120 Hz band sounds more than this share of the time: no pauses between beats
LOW_BAND = butter(4, [25, 120], btype="bandpass", fs=SAMPLE_RATE, output="sos")
FRAME, MIN_LAG, MAX_LAG = 160, 5, 22                 # 80 ms frames; a pitch of 90-400 Hz

# FFmpeg's names of the containers we open (everything else stays closed), and the codecs that lose nothing.
CONTAINERS = {"mov,mp4,m4a,3gp,3g2,mj2", "aac", "amr", "matroska,webm", "mp3", "ogg", "wav", "flac", "aiff", "caf", "w64"}
LOSSLESS = {"flac", "alac", "wavpack", "tta", "ape"}


class AudioError(ValueError):
    """`message` is a sentence for a notice; `short` is a few words for the line under a file."""

    def __init__(self, code: str, message: str, short: str | None = None):
        super().__init__(message)
        self.code, self.message, self.short = code, message, short or message


@dataclass
class Sound:
    samples: np.ndarray         # mono, float32
    rate: int
    format: str                 # WAV, FLAC, MP3, AAC, OPUS...
    lossy: bool


@dataclass
class Decoded:
    signal: np.ndarray          # conditioned, SAMPLE_RATE
    duration: float
    rate: int
    quality: list[Quality]
    format: str = "WAV"
    not_heart: str | None = None    # "voice" or "no_beats" when Quality.not_heart

    @property
    def usable(self) -> bool:
        return not {Quality.too_short, Quality.silent, Quality.clipped, Quality.not_heart} & set(self.quality)


def not_audio() -> AudioError:
    return AudioError("unreadable_audio", t("Файл не похож на звукозапись. Подойдут WAV, FLAC, M4A, MP3 и другие форматы звука."),
                      t("это не звукозапись"))


def too_long() -> AudioError:
    return AudioError("too_long", t("Запись длиннее {n} секунд.", n=f"{MAX_SECONDS:.0f}"), t("длиннее 2 минут"))


def read(data: bytes) -> Sound:
    """The sound of a file, mono. WAV and FLAC (and what else libsndfile knows) directly, the phones' containers through FFmpeg."""
    try:
        info = sf.info(io.BytesIO(data))
        if info.duration > MAX_SECONDS + 1:
            raise too_long()
        x, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        lossy = info.format in ("MP3", "OGG") or info.subtype in ("VORBIS", "OPUS", "MPEG_LAYER_I", "MPEG_LAYER_II", "MPEG_LAYER_III")
        return Sound(x.mean(axis=1), int(rate), info.subtype if info.format == "OGG" else info.format, lossy)
    except AudioError:
        raise
    except Exception:          # libsndfile does not know it: maybe FFmpeg does
        return read_container(data)


def read_container(data: bytes) -> Sound:
    import av                  # FFmpeg: loaded only for the files libsndfile cannot read

    try:
        with av.open(io.BytesIO(data), mode="r") as box:
            if box.format.name not in CONTAINERS:
                raise not_audio()
            stream = next((s for s in box.streams if s.type == "audio"), None)
            if stream is None or not stream.codec_context.sample_rate:
                raise not_audio()
            rate = int(stream.codec_context.sample_rate)
            mono = av.AudioResampler(format="flt", layout="mono", rate=rate)
            parts, total, limit = [], 0, int((MAX_SECONDS + 1) * rate)
            for frame in box.decode(stream):
                for f in mono.resample(frame):
                    a = f.to_ndarray().reshape(-1)
                    parts.append(a)
                    total += len(a)
                if total > limit:
                    raise too_long()
            for f in mono.resample(None):
                parts.append(f.to_ndarray().reshape(-1))
            codec = stream.codec_context.name
    except AudioError:
        raise
    except Exception as e:     # FFmpeg's errors for broken or unknown files
        raise not_audio() from e
    if not parts:
        raise not_audio()
    lossy = not (codec in LOSSLESS or codec.startswith("pcm_"))
    return Sound(np.concatenate(parts).astype(np.float32), rate, codec.upper(), lossy)


def aperiodicity(signal: np.ndarray) -> float:
    """YIN (de Cheveigné & Kawahara, 2002) on the loudest 40% of 80 ms frames: near 0 for a sound with a pitch, near 1 and above for
    thuds, clicks and noise. The median over the frames."""
    n = len(signal) // FRAME
    if n < 4:
        return 1.0
    frames = signal[:n * FRAME].astype(np.float64).reshape(n, FRAME)
    energy = (frames ** 2).sum(1)
    loud = frames[energy >= np.quantile(energy, 0.6)]
    w = FRAME - MAX_LAG
    d = np.stack([((loud[:, :w] - loud[:, k:k + w]) ** 2).sum(1) for k in range(1, MAX_LAG + 1)], axis=1)
    cmnd = d / (np.cumsum(d, axis=1) / np.arange(1, MAX_LAG + 1) + 1e-20)
    return float(np.median(cmnd[:, MIN_LAG - 1:].min(axis=1)))


def heart_check(signal: np.ndarray) -> str | None:
    """None if this can be a heart; "voice" for a sound with a pitch; "no_beats" for a sound that goes on without beats."""
    if aperiodicity(signal) < PITCHED:
        return "voice"
    low = sosfiltfilt(LOW_BAND, signal.astype(np.float64))
    salience = sound_rhythm(low.astype(np.float32), SAMPLE_RATE)["salience"]
    step = SAMPLE_RATE // 100
    e = np.abs(low[:len(low) // step * step]).reshape(-1, step).mean(1)
    steady = float((e > 0.3 * (np.quantile(e, 0.95) + 1e-20)).mean()) if len(e) else 1.0
    return "no_beats" if salience < FLAT or steady > STEADY else None


def decode(data: bytes) -> Decoded:
    s = read(data)
    if s.rate < MIN_RATE:
        raise AudioError("sample_rate_too_low", t("Частота записи {rate} Гц, нужно не меньше {min} Гц.", rate=s.rate, min=MIN_RATE),
                         t("частота записи ниже 2000 Гц"))
    x = s.samples
    duration = len(x) / s.rate
    if duration > MAX_SECONDS:
        raise too_long()
    if not np.isfinite(x).all():
        raise AudioError("unreadable_audio", t("В записи есть повреждённые значения."), t("файл повреждён"))
    quality = []
    if duration < MIN_SECONDS:
        quality.append(Quality.too_short)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak < 1e-4 or float(x.std()) < 1e-5:
        quality.append(Quality.silent)
    elif float((np.abs(x) >= 0.999 * peak).mean()) > 0.05 and peak >= 0.99:
        quality.append(Quality.clipped)
    signal = dsp.condition(x, s.rate) if len(x) else np.zeros(0, np.float32)
    why = None
    if not quality:
        why = heart_check(signal)
        if why:
            quality.append(Quality.not_heart)
        elif sound_rhythm(signal, SAMPLE_RATE)["strength"] < WEAK_RHYTHM:
            quality.append(Quality.weak_rhythm)
    if s.lossy:
        quality.append(Quality.compressed)
    return Decoded(signal, duration, s.rate, quality or [Quality.ok], s.format, why)


def problem(d: Decoded) -> str | None:
    """Why a file cannot be analysed, in a few words for the line under it; None if it can."""
    q = set(d.quality)
    if Quality.too_short in q:
        return t("короче 5 секунд")
    if Quality.silent in q:
        return t("почти тишина")
    if Quality.clipped in q:
        return t("перегружена: слишком громко")
    if Quality.not_heart in q:
        return t("не похоже на сердце: голос, музыка или гудок") if d.not_heart == "voice" else t("не похоже на сердце: шум без ударов")
    return None
