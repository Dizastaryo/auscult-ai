"""Measure every recording: python ml/tools/explore_datasets.py OUT_DIR DATASET...   (read-only on the data)"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

DATA = Path(__file__).resolve().parents[2] / "data"
BANDS = [(0, 25), (25, 45), (45, 80), (80, 150), (150, 250), (250, 400), (400, 600), (600, 1000)]


def find(prefix: str) -> Path:
    return next(d for d in DATA.iterdir() if d.is_dir() and d.name.startswith(prefix))


def files(dataset: str):
    if dataset == "circor":
        return sorted((find("the-circor") / "training_data").glob("*.wav"))
    if dataset == "zchsound":
        return sorted(p for p in find("ZCHSound").rglob("*.wav"))
    if dataset == "bmdhs":
        return sorted((find("BMD-HS") / "train").glob("*.wav"))
    root = find("classification")
    return sorted(p for p in root.rglob("*.wav") if p.parent.name.startswith(("training-", "validation")))


def rhythm(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Autocorrelation peak of the 25-400 Hz envelope: (bpm, strength)."""
    sos = butter(2, [25, min(400, sr / 2 * 0.95)], btype="bandpass", fs=sr, output="sos")
    e = np.abs(sosfiltfilt(sos, x))
    step = sr // 100
    e = e[: len(e) // step * step].reshape(-1, step).mean(1)
    if len(e) < 300:
        return np.nan, np.nan
    e = np.minimum(e, np.quantile(e, 0.98))
    e = np.convolve(e, np.ones(5) / 5, "same")
    e = e - e.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, 2 * len(e))) ** 2)[:160] / (np.arange(len(e), len(e) - 160, -1))
    if ac[0] <= 0:
        return np.nan, 0.0
    ac = ac / ac[0]
    k = 27 + int(np.argmax(ac[27:151]))
    return 6000 / k, float(ac[k])


def measure(path: Path) -> dict:
    raw = path.read_bytes()
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    info = sf.info(path)
    x = x.mean(1)
    peak = np.abs(x).max() if len(x) else 0.0
    r = dict(path=str(path), sr=sr, channels=info.channels, subtype=info.subtype, dur=len(x) / sr, peak=peak, dc=x.mean(), rms=x.std(),
             sha=hashlib.sha1(raw).hexdigest(), pcm=hashlib.sha1(x.tobytes()).hexdigest())
    if peak == 0 or len(x) < sr:
        return r
    r["clip"] = float((np.abs(x) >= 0.999 * peak).mean())
    r["crest"] = peak / (x.std() + 1e-12)
    blk = x[: len(x) // (sr // 4) * (sr // 4)].reshape(-1, sr // 4).std(1)
    r["flat"] = float((blk < 1e-5).mean())          # digital silence
    r["block_cv"] = float(blk.std() / (blk.mean() + 1e-12))  # bursts, friction
    y = resample_poly(x, 2000, sr) if sr != 2000 else x
    f, p = welch(y - y.mean(), 2000, nperseg=1024)
    tot = p.sum() + 1e-20
    for lo, hi in BANDS:
        r[f"b{lo}_{hi}"] = float(p[(f >= lo) & (f < hi)].sum() / tot)
    r["rolloff95"] = float(f[np.searchsorted(np.cumsum(p) / tot, 0.95)])
    floor = np.median(p[(f > 700) & (f < 950)])
    r["hf_floor_db"] = float(10 * np.log10(floor / (p.max() + 1e-30) + 1e-15))
    for hum in (50, 60):
        i = int(np.argmin(np.abs(f - hum * 3)))     # third harmonic: not masked by heart sounds
        r[f"hum{hum}"] = float(10 * np.log10(p[i] / (np.median(p[max(0, i - 8): i + 9]) + 1e-30) + 1e-15))
    r["bpm"], r["rhythm"] = rhythm(y - y.mean(), 2000)
    return r


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for ds in sys.argv[2:]:
        t, rows = time.time(), []
        for p in files(ds):
            try:
                rows.append(measure(p))
            except Exception as e:  # a broken file is a finding, not a crash
                rows.append({"path": str(p), "error": repr(e)})
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{ds}.csv", index=False)
        print(ds, len(df), "errors", int(df.get("error", pd.Series(dtype=str)).notna().sum()), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
