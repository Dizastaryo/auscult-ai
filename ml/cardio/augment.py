"""Waveform augmentation aimed at device shift: the model must not rely on the sensor's frequency response."""
import numpy as np

from .config import SAMPLE_RATE, WINDOW


def random_response(x: np.ndarray, rng: np.random.Generator, max_db: float = 12.0) -> np.ndarray:
    """Smooth random frequency response = a different microphone / stethoscope."""
    spec = np.fft.rfft(x)
    knots = np.linspace(0, len(spec) - 1, 8)
    gain_db = np.interp(np.arange(len(spec)), knots, rng.uniform(-max_db, max_db, 8))
    return np.fft.irfft(spec * 10 ** (gain_db / 20), len(x))


def colored_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.arange(len(spec)), 1)
    noise = np.fft.irfft(spec / f ** rng.uniform(0, 1), n)
    return noise / (noise.std() + 1e-9)


def crop(x: np.ndarray, rng: np.random.Generator, stretch: float = 1.0) -> np.ndarray:
    need = int(WINDOW * stretch)
    if len(x) < need:
        x = np.tile(x, need // max(len(x), 1) + 1)
    s = rng.integers(0, len(x) - need + 1)
    seg = x[s:s + need]
    return seg if need == WINDOW else np.interp(np.linspace(0, need - 1, WINDOW), np.arange(need), seg)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = crop(x, rng, rng.uniform(0.9, 1.1) if rng.random() < 0.5 else 1.0)
    if rng.random() < 0.8:
        x = random_response(x, rng)
    if rng.random() < 0.5:
        snr_db = rng.uniform(5, 30)
        x = x + colored_noise(len(x), rng) * x.std() * 10 ** (-snr_db / 20)
    if rng.random() < 0.15:  # friction / knock artefact
        n = int(rng.uniform(0.05, 0.3) * SAMPLE_RATE)
        s = rng.integers(0, len(x) - n)
        x = x.copy()
        x[s:s + n] += rng.standard_normal(n) * np.hanning(n) * x.std() * rng.uniform(1, 5)
    if rng.random() < 0.5:
        x = -x
    return x.astype(np.float32)
