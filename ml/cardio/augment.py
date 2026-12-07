"""Waveform augmentation aimed at device shift: the model must not rely on the sensor's frequency response."""
import numpy as np

from .config import SAMPLE_RATE, WINDOW


def device_response(x: np.ndarray, rng: np.random.Generator, max_db: float = 12.0) -> np.ndarray:
    """Another stethoscope: a smooth random response, sometimes with a steep roll-off (BMD-HS and ZCHSound cut the top, CirCor does not)."""
    spec = np.fft.rfft(x)
    f = np.linspace(0, SAMPLE_RATE / 2, len(spec))
    gain = np.interp(f, np.linspace(0, SAMPLE_RATE / 2, 8), rng.uniform(-max_db, max_db, 8))
    if rng.random() < 0.3:
        gain -= rng.uniform(6, 24) * np.maximum(0, np.log2(np.maximum(f, 1) / rng.uniform(250, 600)))
    if rng.random() < 0.3:
        gain -= rng.uniform(3, 12) * np.maximum(0, np.log2(rng.uniform(40, 80) / np.maximum(f, 1)))
    return np.fft.irfft(spec * 10 ** (gain / 20), len(x))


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
    # Speed change also blurs heart rate, which alone separates ill from healthy in ZCHSound (AUROC 0.69).
    x = crop(x, rng, rng.uniform(0.85, 1.2) if rng.random() < 0.7 else 1.0)
    if rng.random() < 0.8:
        x = device_response(x, rng)
    if rng.random() < 0.5:
        x = x + colored_noise(len(x), rng) * x.std() * 10 ** (-rng.uniform(5, 35) / 20)
    if rng.random() < 0.15:  # friction / knock artefact
        n = int(rng.uniform(0.05, 0.3) * SAMPLE_RATE)
        s = rng.integers(0, len(x) - n)
        x = x.copy()
        x[s:s + n] += rng.standard_normal(n) * np.hanning(n) * x.std() * rng.uniform(1, 5)
    if rng.random() < 0.1:   # clipping: 20% of ZCHSound clean recordings are clipped
        lim = np.quantile(np.abs(x), rng.uniform(0.97, 0.999))
        x = np.clip(x, -lim, lim)
    if rng.random() < 0.5:
        x = -x
    return x.astype(np.float32)
