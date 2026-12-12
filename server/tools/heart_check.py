"""How well "is it a heart at all" (heartapi.audio.heart_check) works: decode() itself over every heart recording of the local
datasets, and over sounds that are not a heart. The numbers in the docstring of heartapi/audio.py come from this.

    python server/tools/heart_check.py            # downloads the other sounds once into data/nonheart (ESC-50, FSDD)

Heart: CirCor, ZCHSound (clean and noisy), PhysioNet 2016 (good and poor quality), HFrEF (with arrhythmia from the ECG and the
community set), BMD-HS. Not a heart: 4 clips of each of the 50 kinds of ESC-50 (K. J. Piczak, CC BY-NC), speech of six people
(Free Spoken Digit Dataset, ten digits in a row), and tones, hum, noise, music made here. Takes a few minutes on 8 cores.
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "ml")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

DATA = ROOT / "data"
OTHER = DATA / "nonheart"
ESC = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
FSDD = "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings"
SPEAKERS = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]


def fetch(url: str, to: Path) -> None:
    if not to.exists():
        to.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sfL", "--max-time", "60", "-o", str(to), url], check=True)


def other_sounds() -> None:
    fetch(f"{ESC}/meta/esc50.csv", OTHER / "esc50.csv")
    meta = pd.read_csv(OTHER / "esc50.csv")
    for name in meta.groupby("category").head(4).filename:
        fetch(f"{ESC}/audio/{name}", OTHER / "esc50" / name)
    for sp in SPEAKERS:
        for take in range(3):
            out = OTHER / "speech" / f"{sp}_{take}.wav"
            if out.exists():
                continue
            parts = []
            for d in range(10):
                f = OTHER / "fsdd" / f"{d}_{sp}_{take}.wav"
                fetch(f"{FSDD}/{f.name}", f)
                x, sr = sf.read(f, dtype="float32")
                parts += [x, np.zeros(int(0.15 * sr), np.float32)]
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, np.concatenate(parts), sr)
    synth = OTHER / "synth"
    if synth.exists():
        return
    synth.mkdir(parents=True)
    rng, sr = np.random.default_rng(7), 8000
    t = np.arange(12 * sr) / sr
    noise = rng.standard_normal(len(t))
    sounds = {f"tone_{hz}": np.sin(2 * np.pi * hz * t) + 0.05 * noise for hz in (100, 150, 200, 300, 440, 1000)}
    sounds["hum_mains"] = sum(np.sin(2 * np.pi * 50 * k * t) / k for k in range(1, 8)) + 0.05 * noise
    sounds["noise_white"] = noise
    sounds["noise_pink"] = np.fft.irfft(np.fft.rfft(noise) / np.sqrt(np.maximum(np.fft.rfftfreq(len(t), 1 / sr), 1)), len(t))
    melody = np.zeros(len(t))
    for start in np.arange(0, 12, 0.375):
        a, b = int(start * sr), int((start + 0.35) * sr)
        hz, tt = rng.choice([261.6, 293.7, 329.6, 392.0, 440.0]), t[a:b] - start
        melody[a:b] += sum(np.sin(2 * np.pi * hz * k * tt) / k ** 1.5 for k in range(1, 6)) * np.exp(-3 * tt)
    sounds["music"] = melody + 0.3 * sum(np.sin(2 * np.pi * hz * t) for hz in (130.8, 164.8, 196.0))
    for name, x in sounds.items():
        sf.write(synth / f"{name}.wav", (0.5 * x / np.abs(x).max()).astype(np.float32), sr)


def corpus() -> list[tuple[str, str, Path]]:
    items = []
    m = pd.read_csv(DATA / "manifest.csv")
    for r in m.itertuples():
        kind = {0: "circor", 1: "circor_murmur", 2: "circor_poor"}.get(r.murmur, "circor") if r.dataset == "circor" else "zchsound"
        items.append(("heart", kind, DATA / r.path.replace("..\\data\\", "").replace("../data/", "")))
    items += [("heart", "zchsound_noisy", p) for p in sorted((DATA / "ZCHSound" / "Noise Heartsound Data Details").glob("*.wav"))]
    a = pd.read_csv(DATA / "adult_manifest.csv")
    items += [("heart", "hfref_irregular" if r.irregular == 1 else "hfref", DATA / r.path.replace("..\\data\\", "").replace("../data/", ""))
              for r in a.itertuples()]
    items += [("heart", "hfref_community", p) for p in sorted((DATA / "HFrEF_community_scenario_test_set" / "test_set").glob("*_PCG.wav"))]
    pn = next(DATA.glob("classification-of-heart-sound-recordings-*"))
    for part in sorted(pn.glob("training-*")):
        sqi = pd.read_csv(part / "REFERENCE-SQI.csv", header=None, names=["rec", "label", "sqi"])
        items += [("heart", "physionet" if r.sqi == 1 else "physionet_poor", part / f"{r.rec}.wav") for r in sqi.itertuples()]
    items += [("heart", "bmd", p) for p in sorted((next(DATA.glob("BMD-HS-Dataset-*")) / "train").glob("*.wav"))]
    meta = pd.read_csv(OTHER / "esc50.csv").set_index("filename")
    items += [("other", "esc50:" + meta.loc[p.name, "category"], p) for p in sorted((OTHER / "esc50").glob("*.wav"))]
    items += [("other", "speech", p) for p in sorted((OTHER / "speech").glob("*.wav"))]
    items += [("other", "synth:" + p.stem, p) for p in sorted((OTHER / "synth").glob("*.wav"))]
    return items


def judge(item):
    from heartapi.audio import AudioError, decode
    group, kind, path = item
    try:
        d = decode(Path(path).read_bytes())
        return group, kind, d.usable, d.not_heart, ",".join(q.value for q in d.quality)
    except AudioError as e:
        return group, kind, False, None, "error:" + e.code


def main() -> None:
    other_sounds()
    items = corpus()
    with ProcessPoolExecutor() as ex:
        rows = pd.DataFrame(ex.map(judge, items, chunksize=32), columns=["group", "kind", "usable", "why", "quality"])
    rows["not_heart"] = rows.why.notna()
    poor = rows.kind.isin(["circor_poor", "physionet_poor"])
    heart = rows.group == "heart"
    print("Heart recordings turned away as not a heart:")
    print(rows[heart].groupby("kind").not_heart.agg(["size", "sum", "mean"]).round(4).to_string())
    good = heart & ~poor
    print(f"good quality: {rows[good].not_heart.sum()} of {good.sum()} ({100 * rows[good].not_heart.mean():.2f}%): "
          f"pitch {(rows[good].why == 'voice').sum()}, no beats {(rows[good].why == 'no_beats').sum()}")
    other = rows[~heart].assign(family=rows[~heart].kind.str.split(":").str[0])
    print("\nOther sounds not analysed (not a heart, or too short to be one):")
    print(other.groupby("family").usable.agg(lambda u: f"{(~u).sum()} of {len(u)} ({100 * (~u).mean():.0f}%)").to_string())
    print("passed as a heart:", sorted(other[other.usable].kind.str.split(":").str[-1].unique()))


if __name__ == "__main__":
    main()
