"""Signal conditioning. The iOS app must reproduce `condition` exactly; spectrograms live inside the model graph."""
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from .config import BAND_HZ, HOP, SAMPLE_RATE, WINDOW

SOS = butter(2, BAND_HZ, btype="bandpass", fs=SAMPLE_RATE, output="sos")  # causal: trivial to port to Swift


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return x
    g = gcd(sr, SAMPLE_RATE)
    return resample_poly(x, SAMPLE_RATE // g, sr // g)


def condition(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    return sosfilt(SOS, resample(x, sr)).astype(np.float32)


def load(path: str | Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return condition(x.mean(axis=1), sr)


def windows(x: np.ndarray) -> np.ndarray:
    """Overlapping windows covering the whole signal; short signals are tiled."""
    if len(x) < WINDOW:
        x = np.tile(x, WINDOW // max(len(x), 1) + 1)[:WINDOW]
    starts = list(range(0, len(x) - WINDOW + 1, HOP))
    if starts[-1] != len(x) - WINDOW:
        starts.append(len(x) - WINDOW)
    return np.stack([x[s:s + WINDOW] for s in starts])
