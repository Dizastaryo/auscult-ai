"""Heart cycle segmentation: which of S1, systole, S2, diastole sounds in every 10 ms frame, and the beats that follow from it.

Two parts, as in the best published methods (Springer et al., IEEE TBME 2016; Renna et al., IEEE JBHI 2019; McDonald et al., PLOS Digit
Health 2024, the winner of the PhysioNet 2022 challenge):
1. A frame model gives the probability of each state in every frame: a network (SegNet), or the logistic baseline of this module.
2. A hidden semi-Markov model decodes them into a sequence that obeys the heart, S1 -> systole -> S2 -> diastole -> S1 ..., each state
   lasting as long as it can at this heart rate. Viterbi over explicit durations finds
       argmax over segmentations of  sum over segments [ log P(duration | state) + sum over its frames log( p(state | frame) / p(state) ) ],
   the posterior divided by the prior being the scaled likelihood of a hybrid network/HMM (Bourlard & Morgan, 1994).
The heart rate comes from the autocorrelation of the S1 evidence and the S1-S2 interval from its cross-correlation with the S2 evidence,
so the durations follow each recording, a child's 150 beats a minute and an adult's 60 alike. Improvement over the fixed duration spread
of Springer's model: a second pass widens the spread of diastole to the beat-to-beat variation the first pass found, so an irregular
rhythm (atrial fibrillation) is not forced into a regular one.

Labels: CirCor's hand-made state annotations (3163 recordings, about half of their time annotated); PhysioNet 2016's hand-corrected ones
(other stethoscopes and people, mostly adults) are the external test. Metric: an S1 or S2 is found when the centre of a decoded one lies
within 60 ms of the centre of an annotated one (the convention of Springer 2016 and Renna 2019), counted inside annotated stretches only.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

from .config import SAMPLE_RATE

FPS = 100                                  # frames per second: the networks' 10 ms hop at 2 kHz (model.FRAME_HOP)
STATES = ("S1", "systole", "S2", "diastole")
S1, SYS, S2, DIA = range(4)
IGNORE = -1
TOLERANCE = 6                              # frames: 60 ms
# Durations in frames, measured on CirCor's annotations (medians: S1 120 ms, S2 100 ms; 5-95%: 80-160, 73-140 ms)
S1_MEAN, S1_SD, S2_MEAN, S2_SD = 12.0, 2.5, 10.0, 2.5
SYS_SD = 2.5
MIN_CYCLE, MAX_CYCLE = 0.27, 2.0           # seconds: 30-220 beats a minute (children)
ADULT_MIN_CYCLE = 0.4                      # adults: up to 150 a minute; their S1-S2 gap (0.3-0.4 s) must not pass for a beat


def pool(workers: int, initializer=None, initargs=()):
    """Worker processes started fresh ("spawn"), never forked: a forked child of a process that has used torch's thread pool hangs on
    its first torch call on Linux (it did on Kaggle, for ten hours). Windows spawns anyway."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=initializer, initargs=initargs)


# ---------- labels

def frames_of(seconds: float) -> int:
    return int(round(seconds * FPS))


def circor_labels(tsv: Path, n: int) -> np.ndarray:
    """CirCor .tsv (start s, end s, state 0-4; 0 = not annotated) -> a state per frame, IGNORE where not annotated."""
    out = np.full(n, IGNORE, dtype=np.int8)
    t = pd.read_csv(tsv, sep="\t", header=None, names=["a", "b", "s"])
    for a, b, s in t.itertuples(index=False):
        if s:
            out[frames_of(a):frames_of(b)] = int(s) - 1
    return out


NAMES = {"S1": S1, "systole": SYS, "S2": S2, "diastole": DIA}


def physionet_labels(mat: Path, n: int) -> np.ndarray:
    """PhysioNet 2016 hand-corrected annotation (start sample at 2 kHz, state name; '(N'...'N)' marks noise) -> a state per frame."""
    from scipy.io import loadmat
    rows = loadmat(mat)["state_ans"]
    starts = [int(np.asarray(r[0]).ravel()[0]) for r in rows]
    names = [str(np.asarray(r[1]).ravel()[0].ravel()[0]) for r in rows]
    out = np.full(n, IGNORE, dtype=np.int8)
    noisy = False
    for i, (start, name) in enumerate(zip(starts, names)):
        if name == "(N":
            noisy = True
            continue
        if name == "N)":
            noisy = False
            continue
        if noisy or name not in NAMES or i + 1 >= len(starts):
            continue                                 # the last mark only opens a state: its end is unknown
        a, b = start * FPS // SAMPLE_RATE, starts[i + 1] * FPS // SAMPLE_RATE
        out[a:b] = NAMES[name]
    return out


# ---------- the logistic baseline: envelopes in four bands, with context

BANDS = ((25, 50), (50, 100), (100, 200), (200, 400))
CONTEXT = 12                                # frames each side: 120 ms
_SOS = [butter(4, b, btype="bandpass", fs=SAMPLE_RATE, output="sos") for b in BANDS]


def envelopes(x: np.ndarray) -> np.ndarray:
    """Conditioned 2 kHz signal -> [frames, 4 bands + 1 homomorphic], log envelopes standardised within the recording."""
    n = len(x) // (SAMPLE_RATE // FPS)
    cols = []
    for sos in _SOS:
        e = np.abs(hilbert(sosfiltfilt(sos, x.astype(np.float64))))
        cols.append(e[:n * (SAMPLE_RATE // FPS)].reshape(n, -1).mean(1))
    broad = np.abs(hilbert(x.astype(np.float64)))
    homo = np.exp(sosfiltfilt(butter(1, 8, fs=SAMPLE_RATE, output="sos"), np.log(broad + 1e-9)))       # Springer's homomorphic envelope
    cols.append(homo[:n * (SAMPLE_RATE // FPS)].reshape(n, -1).mean(1))
    f = np.log(np.stack(cols, axis=1) + 1e-9)
    return ((f - f.mean(0)) / (f.std(0) + 1e-9)).astype(np.float32)


def with_context(f: np.ndarray, k: int = CONTEXT, step: int = 3) -> np.ndarray:
    """Each frame with its neighbours every `step` frames up to k each side: the shape of a sound, not one instant of it."""
    pad = np.pad(f, ((k, k), (0, 0)), mode="edge")
    return np.concatenate([pad[k + d:k + d + len(f)] for d in range(-k, k + 1, step)], axis=1)


# ---------- durations from the recording itself

@dataclass
class Rhythm:
    cycle: float          # frames per beat
    systole_gap: float    # frames from the start of S1 to the start of S2

    @property
    def bpm(self) -> float:
        return 60 * FPS / self.cycle


def autocorr(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / (ac[0] + 1e-12)


def systole_gap(post: np.ndarray, cycle: int) -> int:
    """The strongest lag from S1 to S2 evidence shorter than half a beat plus 50 ms (systole is shorter than diastole except at the
    fastest rates)."""
    s1, s2 = post[:, S1], post[:, S2]
    a, b = s1 - s1.mean(), s2 - s2.mean()
    cross = np.array([float((a[:len(a) - k] * b[k:]).sum()) for k in range(min(cycle, len(a)))]) if cycle else np.zeros(1)
    lo2, hi2 = int(S1_MEAN) + 3, min(cycle // 2 + 5, len(cross))
    return lo2 + int(np.argmax(cross[lo2:hi2])) if hi2 > lo2 else int(0.45 * cycle)


def rhythm_of(post: np.ndarray, min_cycle: float = MIN_CYCLE) -> Rhythm:
    """Heart rate: the strongest repetition of the S1 evidence between min_cycle and 2 s; S1-S2 gap: see systole_gap."""
    s1 = post[:, S1]
    ac = autocorr(s1)
    lo, hi = frames_of(min_cycle), min(frames_of(MAX_CYCLE), len(ac) - 1)
    if hi <= lo:
        return Rhythm(cycle=60.0, systole_gap=25.0)
    cycle = lo + int(np.argmax(ac[lo:hi]))
    return Rhythm(cycle=float(cycle), systole_gap=float(systole_gap(post, cycle)))


def durations(r: Rhythm, diastole_sd: float | None = None) -> list[tuple[float, float]]:
    """Mean and spread of each state's duration in frames (Springer 2016, the spread of diastole widened for irregular rhythms)."""
    sys_mean = max(r.systole_gap - S1_MEAN, 4.0)
    dia_mean = max(r.cycle - r.systole_gap - S2_MEAN, 6.0)
    dia_sd = diastole_sd if diastole_sd is not None else 0.07 * r.cycle + 0.6
    return [(S1_MEAN, S1_SD), (sys_mean, SYS_SD), (S2_MEAN, S2_SD), (dia_mean, max(dia_sd, 0.07 * r.cycle + 0.6))]


def log_duration(mean: float, sd: float, top: int) -> tuple[np.ndarray, np.ndarray]:
    """log P(d) and log P(D >= d) for d = 1..top of a Gaussian discretised to whole frames (at least one frame long)."""
    d = np.arange(1, top + 1, dtype=np.float64)
    logp = -0.5 * ((d - mean) / sd) ** 2
    logp -= np.logaddexp.reduce(logp)
    survival = np.logaddexp.accumulate(logp[::-1])[::-1]
    return logp, survival


# ---------- hidden semi-Markov Viterbi

def viterbi(loglik: np.ndarray, dur: list[tuple[float, float]], with_score: bool = False):
    """loglik [T, 4] (log scaled likelihoods) -> the best state per frame of a cyclic S1 -> systole -> S2 -> diastole chain with explicit
    durations. The first and the last segment may be cut by the ends of the recording: they are scored with P(D >= d)."""
    T = len(loglik)
    tops = [int(min(T, max(np.ceil(m + 4 * s), m * 1.6) + 1)) for m, s in dur]
    tables = [log_duration(m, s, top) for (m, s), top in zip(dur, tops)]
    cum = np.vstack([np.zeros((1, 4)), np.cumsum(loglik, axis=0)])
    delta = np.full((T + 1, 4), -np.inf)
    back = np.zeros((T + 1, 4), dtype=np.int32)
    for t in range(1, T + 1):
        for j in range(4):
            logp, surv = tables[j]
            D = min(tops[j], t)
            d = np.arange(1, D + 1)
            emit = cum[t, j] - cum[t - d, j]
            prev = delta[t - d, (j - 1) % 4]
            score = prev + logp[:D] + emit
            if t <= D:                                   # a first segment that began before the recording
                score[t - 1] = max(score[t - 1], np.log(0.25) + surv[t - 1] + emit[t - 1])
            k = int(np.argmax(score))
            delta[t, j], back[t, j] = score[k], k + 1
    # the last segment may run past the end: compare every state ending its segment at T with a cut-off duration
    best, end_state, end_d = -np.inf, 0, 1
    for j in range(4):
        logp, surv = tables[j]
        D = min(tops[j], T)
        d = np.arange(1, D + 1)
        score = delta[T - d, (j - 1) % 4] + surv[:D] + (cum[T, j] - cum[T - d, j])
        if T <= D:
            score[T - 1] = max(score[T - 1], np.log(0.25) + surv[T - 1] + cum[T, j])
        k = int(np.argmax(score))
        if score[k] > best:
            best, end_state, end_d = score[k], j, k + 1
    out = np.empty(T, dtype=np.int8)
    t, j, d = T, end_state, end_d
    score_of_best = best
    while t > 0:
        out[t - d:t] = j
        t -= d
        j = (j - 1) % 4
        if t > 0:
            d = int(back[t, j])
    return (out, float(score_of_best)) if with_score else out


def decode(post: np.ndarray, prior: np.ndarray | None = None, min_cycle: float = MIN_CYCLE) -> np.ndarray:
    """Posteriors [T, 4] -> states [T]. Two passes: the second takes the spread of diastole from the beats the first one found.
    min_cycle: the shortest beat allowed (ADULT_MIN_CYCLE for adults, whose S1-S2 gap must not pass for a beat)."""
    prior = np.full(4, 0.25) if prior is None else prior
    loglik = np.log(np.clip(post, 1e-6, 1)) - np.log(prior)
    r = rhythm_of(post, min_cycle)
    first = viterbi(loglik, durations(r))
    dia = np.array([len(run) for state, run in runs(first) if state == DIA][1:-1])      # inner diastoles: whole ones
    if len(dia) >= 3:
        spread = float(np.std(dia))
        if spread > 0.07 * r.cycle + 0.6:
            return viterbi(loglik, durations(r, diastole_sd=1.2 * spread))
    return first


# ---------- what the states mean

def runs(states: np.ndarray):
    """(state, indices) of every run of one state."""
    if len(states) == 0:
        return
    edges = np.flatnonzero(np.diff(states)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(states)]):
        yield int(states[a]), np.arange(a, b)


def events(states: np.ndarray, which: int, whole: bool = False) -> np.ndarray:
    """Centres (frames) of the runs of one state; `whole`: only runs that do not touch either end (a sound cut in half is not one)."""
    out = [idx.mean() for s, idx in runs(states)
           if s == which and (not whole or (idx[0] > 0 and idx[-1] < len(states) - 1))]
    return np.array(out)


def event_f1(pred: np.ndarray, ref: np.ndarray, which: int, tol: int = TOLERANCE) -> tuple[int, int, int]:
    """(true positives, decoded, annotated) of one sound inside the annotated stretches. A decoded centre within `tol` frames of an
    annotated one matches it, each annotated sound once. Sounds cut by a stretch's edge are left out on both sides."""
    tp = n_pred = n_ref = 0
    for s, idx in runs((ref != IGNORE).astype(np.int8)):
        if s != 1:
            continue
        a, b = idx[0], idx[-1] + 1
        r = events(ref[a:b], which, whole=True)
        p = events(pred[a:b], which)
        p = p[(p > tol) & (p < b - a - 1 - tol)] if len(p) else p
        used = np.zeros(len(r), dtype=bool)
        for c in p:
            free = np.flatnonzero(~used)
            if len(free) == 0:
                break
            k = free[int(np.argmin(np.abs(r[free] - c)))]
            if abs(r[k] - c) <= tol:
                used[k] = True
                tp += 1
        n_pred += len(p)
        n_ref += len(r)
    return tp, n_pred, n_ref


def f1(tp: int, n_pred: int, n_ref: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_ref if n_ref else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


@dataclass
class Beat:
    s1: int            # first frame of S1
    s2: int            # first frame of S2
    end: int           # first frame of the next S1

    @property
    def systole_ms(self) -> float:
        return (self.s2 - self.s1) * 1000 / FPS

    @property
    def diastole_ms(self) -> float:
        return (self.end - self.s2) * 1000 / FPS

    @property
    def rr_ms(self) -> float:
        return (self.end - self.s1) * 1000 / FPS


def beats(states: np.ndarray) -> list[Beat]:
    """Whole beats: S1 ... S2 ... up to the next S1."""
    starts = {S1: [], S2: []}
    for s, idx in runs(states):
        if s in starts:
            starts[s].append(int(idx[0]))
    s1s, s2s = np.array(starts[S1]), np.array(starts[S2])
    out = []
    for a, b in zip(s1s[:-1], s1s[1:]):
        inner = s2s[(s2s > a) & (s2s < b)]
        if len(inner) == 1:
            out.append(Beat(int(a), int(inner[0]), int(b)))
    return out


def summary(states: np.ndarray) -> dict:
    """Pulse, its regularity and the share of systole: what a doctor reads from the timing of the tones."""
    b = beats(states)
    if len(b) < 3:
        return {"beats": len(b), "bpm": None, "rr_cv": None, "systole_share": None}
    rr = np.array([x.rr_ms for x in b])
    sys = np.array([x.systole_ms for x in b])
    return {"beats": len(b), "bpm": float(60000 / np.median(rr)), "rr_cv": float(rr.std() / rr.mean()),
            "systole_ms": float(np.median(sys)), "diastole_ms": float(np.median([x.diastole_ms for x in b])),
            "systole_share": float(np.median(sys / rr))}
