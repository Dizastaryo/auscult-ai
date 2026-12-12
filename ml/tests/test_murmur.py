"""The murmur measurements mean what they say: on synthetic hearts with a murmur of known timing, shape and loudness."""
import numpy as np
import pytest

from cardio import murmur as mm
from cardio import segment as sg

SR = 2000


def heart_with_murmur(timing=None, shape="plateau", loud=0.3, seconds=12, cycle=0.8, seed=0):
    """S1 and S2 as short low tones; a band-limited noise murmur in systole; and the true states per 10 ms frame."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = 0.01 * rng.standard_normal(n)
    states = np.full(n // 20, sg.DIA, dtype=np.int8)
    burst = lambda f, d: np.sin(2 * np.pi * f * np.arange(int(d * SR)) / SR) * np.hanning(int(d * SR))
    t = 0.05
    while t + cycle < seconds:
        s1, sys_len, s2 = t, 0.26 * cycle, 0.1
        a = int(s1 * SR)
        x[a:a + int(0.12 * SR)] += burst(50, 0.12)
        b = int((s1 + 0.12 + sys_len) * SR)
        x[b:b + int(s2 * SR)] += 0.7 * burst(70, s2)
        f = lambda sec: int(round(sec * 100))
        states[f(s1):f(s1 + 0.12)] = sg.S1
        states[f(s1 + 0.12):f(s1 + 0.12 + sys_len)] = sg.SYS
        states[f(s1 + 0.12 + sys_len):f(s1 + 0.12 + sys_len + s2)] = sg.S2
        if timing:
            lo, hi = {"early": (0.0, 0.5), "mid": (0.25, 0.75), "holo": (0.0, 1.0)}[timing]
            m0, m1 = int((s1 + 0.12 + lo * sys_len) * SR), int((s1 + 0.12 + hi * sys_len) * SR)
            k = m1 - m0
            env = {"plateau": np.ones(k), "decrescendo": np.linspace(1, 0.1, k),
                   "diamond": np.concatenate([np.linspace(0.1, 1, k // 2), np.linspace(1, 0.1, k - k // 2)])}[shape]
            noise = np.convolve(rng.standard_normal(k), np.ones(4) / 4, "same")          # mostly 100-400 Hz
            x[m0:m1] += loud * env * noise / noise.std()
        t += cycle
    return x.astype(np.float32), states


def measure(**kw):
    x, states = heart_with_murmur(**kw)
    return mm.describe_recording(x, states)


def test_no_murmur_quiet_systole():
    d = measure()
    assert d is not None and d.beats >= 10
    assert d.excess_db < 6 and d.vs_tones_db < -15


@pytest.mark.parametrize("timing", ["early", "mid", "holo"])
def test_timing_is_where_the_excess_lies(timing):
    d = measure(timing=timing)
    early, mid, late = d.thirds
    if timing == "holo":
        assert min(early, mid, late) > 6
    elif timing == "early":
        assert early > late + 6
    else:
        assert mid > early and mid > late


def test_shape_and_loudness():
    diamond, decres = measure(timing="holo", shape="diamond"), measure(timing="holo", shape="decrescendo")
    assert 0.25 < diamond.peak_at < 0.75 and diamond.rise > 0 > diamond.fall
    assert decres.peak_at < 0.35 and decres.fall < 0
    soft, loud = measure(timing="holo", loud=0.1), measure(timing="holo", loud=0.6)
    assert loud.vs_tones_db > soft.vs_tones_db + 8 and loud.excess_db > soft.excess_db + 8
