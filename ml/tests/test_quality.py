"""cardio.quality: a murmur and an irregular rhythm are not poor quality; noise is."""
import numpy as np

from cardio import quality as q
from cardio import segment as sg


def _heart(rr_ms: list[int], murmur: float = 0.0, noise: float = 0.0, seed: int = 0):
    """A synthetic heart at 2 kHz: S1 and S2 thuds, optionally a systolic murmur in every beat and noise; and its true states."""
    rng = np.random.default_rng(seed)
    x, states = [], []
    for rr in rr_ms:
        n, fr = rr * 2, rr // 10
        b = np.zeros(n)
        t = np.arange(120) / 2000
        thud = np.sin(2 * np.pi * 50 * t) * np.hanning(120)
        b[:120] += thud
        s2 = int(0.35 * n)
        b[s2:s2 + 120] += 0.7 * thud
        if murmur:
            b[160:s2 - 40] += murmur * rng.normal(0, 1, s2 - 200) * np.hanning(s2 - 200) * np.sin(np.linspace(0, np.pi, s2 - 200))
        x.append(b)
        st = np.full(fr, sg.DIA)
        st[:6], st[6:s2 // 20], st[s2 // 20:s2 // 20 + 6] = sg.S1, sg.SYS, sg.S2
        states.append(st)
    x, states = np.concatenate(x), np.concatenate(states)
    x = x + noise * rng.normal(0, 1, len(x)) * np.sqrt(np.mean(x ** 2))
    post = np.eye(4)[states] * 0.9 + 0.025
    return x.astype(np.float32), post, states


def test_a_murmur_and_an_irregular_rhythm_stay_good_noise_does_not():
    regular = q.measure(*_heart([800] * 12))
    murmur = q.measure(*_heart([800] * 12, murmur=0.4))
    irregular = q.measure(*_heart(list(np.random.default_rng(1).integers(500, 1200, 12))))
    noisy = q.measure(*_heart([800] * 12, noise=1.5))
    for good in (regular, murmur, irregular):
        assert good["consistency"] > noisy["consistency"] + 0.2
        assert good["sync_snr_db"] > noisy["sync_snr_db"] + 3
        assert good["floor_db"] < noisy["floor_db"]
    assert regular["beats"] >= 9 and abs(regular["coverage"] - 1) < 0.15


def test_too_few_beats_give_no_beat_measures():
    x, post, states = _heart([800, 800])
    m = q.measure(x, post, states)
    assert np.isnan(m["consistency"]) and m["beats"] < 3


def test_the_childrens_split_is_frozen():
    """The folds come from cardio/splits/children.csv; the locked test must be the one every model of this project was checked on."""
    import hashlib
    import pandas as pd
    from cardio.manifest import FROZEN
    s = pd.read_csv(FROZEN, dtype={"fold": str}, keep_default_na=False)
    assert set(s.fold) == {"0", "1", "2", "3", "4", "test"} and s.group.is_unique
    test = sorted(s.group[s.fold == "test"])
    assert hashlib.sha1(",".join(test).encode()).hexdigest() == "4c7c11da96356533c08bd1eeef8d7c95be79666b"


def test_one_heartbeat_for_the_screen():
    """Two tones where they are, the murmur between them, nothing drawn from too few beats."""
    from cardio import murmur as mm
    x, _, states = _heart([800] * 10, murmur=0.4)
    c = mm.heart_cycle(x, states, (states == sg.SYS) * 0.9)
    curve, prob, at = np.array(c["curve"]), np.array(c["murmur"]), np.linspace(0, 1, 120)
    assert len(curve) == len(prob) == 120 and curve.max() == 1 and curve.min() >= 0
    assert abs(c["cycle_ms"] - 800) < 60 and c["beats"] >= 8 and 0 < c["s1_end"] < c["s2_start"] < c["s2_end"] < 1
    s1, s2 = at < c["s1_end"], (at > c["s2_start"]) & (at < c["s2_end"])
    systole, diastole = (at > c["s1_end"] + 0.05) & (at < c["s2_start"] - 0.05), at > c["s2_end"] + 0.15
    assert min(curve[s1].max(), curve[s2].max()) > 0.8 > curve[diastole].mean()
    assert curve[systole].mean() > curve[diastole].mean() + 0.1 and prob[systole].mean() > 0.7 > 0.2 > prob[diastole].mean()
    assert mm.heart_cycle(x, states)["murmur"] == []
    short, _, few = _heart([800] * 3)
    assert mm.heart_cycle(short, few) is None


def test_what_counts_as_coloured():
    from cardio.heartbeat_check import coloured, interval
    c = {"curve": [0.5] * 120, "s1_end": 0.2, "s2_start": 0.5, "s2_end": 0.7, "murmur": [1.0 if 0.2 < i / 119 < 0.5 else 0.0 for i in range(120)]}
    assert coloured(c)["systole"] > 0.9 and coloured(c)["diastole"] == 0
    lo, hi = interval(8, 10)
    assert lo < 0.8 < hi and abs(lo - 0.49) < 0.01 and abs(hi - 0.943) < 0.01           # Wilson's interval of 8 of 10
