"""A murmur described the way a cardiologist describes it: when in systole (early, mid, late, holosystolic), its shape (crescendo,
decrescendo, diamond, plateau), how loud against the heart tones (Levine grade), its pitch, its quality (harsh, blowing), and the point
where it is loudest.

Every beat found by the segmentation (cardio.segment) is mapped onto one phase axis (S1, systole, S2, diastole: each stretched to a fixed
number of bins) and the beats are averaged in that frame: the heart's sounds add up, the noise around them averages out (by about the
square root of the number of beats), and a murmur that lives in the same part of every beat stands out. The descriptions are then
measured on this average beat, so each has a physical meaning a doctor can check:
- timing and shape: where in systole the energy above the quiet level of the cycle lies, and how it rises and falls;
- loudness: the murmur's energy against the energy of S1 and S2 (a murmur as loud as the tones is grade III and above);
- pitch: the spectral centroid of that excess energy; quality: how flat (noise-like, harsh) or tonal (blowing, musical) its spectrum is.
Learnt models only map these measurements to the cardiologists' words (CirCor's annotations), with nested cross-validation and the
locked test opened once.
"""
from dataclasses import dataclass

import numpy as np
import torch

from . import segment as sg
from .model import Frontend, mel_filters, N_FFT

BINS = {sg.S1: 8, sg.SYS: 24, sg.S2: 8, sg.DIA: 32}           # bins of the phase axis per state
EDGES = np.cumsum([0, *BINS.values()])                         # S1 0-8, systole 8-32, S2 32-40, diastole 40-72
PHASES = int(EDGES[-1])
_FRONT = Frontend(64).eval()
MEL_HZ = None


def mel_centres() -> np.ndarray:
    """Centre frequency of each of the 64 mel bands of the Frontend."""
    global MEL_HZ
    if MEL_HZ is None:
        fb = mel_filters(64)
        freqs = np.linspace(0, 1000, N_FFT // 2 + 1)
        MEL_HZ = (fb * freqs).sum(1) / np.maximum(fb.sum(1), 1e-9)
    return MEL_HZ


@torch.no_grad()
def spectrogram(x: np.ndarray) -> np.ndarray:
    """log-power [64 mel, frames at 100 per second]: the 32 ms view of the models' front end, without its normalisation over the window."""
    t = torch.tensor(x[None], dtype=torch.float32)
    t = t - t.mean()
    t = t / torch.sqrt((t * t).mean() + 1e-12)
    p = _FRONT.power(t, 64)[0, :, :len(x) // 20]
    return torch.log10(p + 1e-6).numpy()


def phase_map(beat: sg.Beat, s1_end: int, s2_end: int) -> list[tuple[int, np.ndarray]]:
    """For one beat: (state, frame indices resampled to the state's bins)."""
    spans = [(sg.S1, beat.s1, s1_end), (sg.SYS, s1_end, beat.s2), (sg.S2, beat.s2, s2_end), (sg.DIA, s2_end, beat.end)]
    out = []
    for state, a, b in spans:
        if b <= a:
            return []
        out.append((state, np.clip(np.round(np.linspace(a, b - 1, BINS[state])).astype(int), a, b - 1)))
    return out


def aligned_beats(spec: np.ndarray, states: np.ndarray, murmur: np.ndarray | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Every whole beat's spectrogram on the phase axis, [mel, PHASES] each (and its murmur probability profile, if given)."""
    ends = {}
    for s, idx in sg.runs(states):
        ends[int(idx[0])] = int(idx[-1]) + 1
    aligned, mprof = [], []
    for b in sg.beats(states):
        m = phase_map(b, ends.get(b.s1, b.s1 + 1), ends.get(b.s2, b.s2 + 1))
        if not m or b.end > spec.shape[1] or (states[b.s1:b.end] == sg.IGNORE).any():
            continue                                     # a beat across a stretch nobody annotated is not a beat
        aligned.append(np.concatenate([spec[:, idx] for _, idx in m], axis=1))
        if murmur is not None:
            mprof.append(np.concatenate([murmur[idx] for _, idx in m]))
    return aligned, mprof


def average_beat(spec: np.ndarray, states: np.ndarray, murmur: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, int]:
    """[mel, PHASES] median over beats of the phase-aligned spectrogram (and of the murmur probability, if given); and the number of
    beats used. The median, not the mean: one cough in one beat does not change it."""
    aligned, mprof = aligned_beats(spec, states, murmur)
    if not aligned:
        return np.full((spec.shape[0], PHASES), np.nan), None, 0
    avg = np.median(np.stack(aligned), axis=0)
    return avg, (np.median(np.stack(mprof), axis=0) if mprof else None), len(aligned)


CYCLE_POINTS = 120
CYCLE_RANGE_DB = 30.0
MIN_CYCLE_BEATS = 5


def heart_cycle(x: np.ndarray, states: np.ndarray, murmur: np.ndarray | None = None) -> dict | None:
    """One heartbeat as the segmentation heard it, for the screen: the median of all whole beats on an even time axis from S1 to the next
    S1. curve: loudness in the heart's band (25-400 Hz), 1 at the loudest, 0 at 30 dB below; murmur: how likely a murmur sounds there;
    s1_end, s2_start, s2_end: where the tones lie, as shares of the cycle. None with fewer than five whole beats."""
    spec = spectrogram(x)
    n = min(spec.shape[1], len(states))
    spec, states, murmur = spec[:, :n], states[:n], None if murmur is None else murmur[:n]
    avg, profile, beats = average_beat(spec, states, murmur)
    if beats < MIN_CYCLE_BEATS:
        return None
    length = {s: float(np.median([len(i) for k, i in sg.runs(states) if k == s])) for s in BINS}      # frames each state lasts
    edges = np.cumsum([0.0, *(length[s] for s in (sg.S1, sg.SYS, sg.S2, sg.DIA))])
    bins = np.concatenate([np.linspace(edges[k], edges[k + 1], b, endpoint=False) + length[s] / b / 2
                           for k, (s, b) in enumerate(BINS.items())])                                # the time of every phase bin
    at = np.linspace(0, edges[-1], CYCLE_POINTS)
    hz = mel_centres()
    loud = 10 * np.log10((10 ** avg[(hz >= 25) & (hz <= 400)]).sum(axis=0) + 1e-12)
    loud = np.interp(at, bins, loud)
    curve = np.clip(1 + (loud - loud.max()) / CYCLE_RANGE_DB, 0, 1)
    return {"curve": [round(float(v), 3) for v in curve],
            "murmur": [] if profile is None else [round(float(v), 3) for v in np.interp(at, bins, profile)],
            "s1_end": round(float(edges[1] / edges[-1]), 3), "s2_start": round(float(edges[2] / edges[-1]), 3),
            "s2_end": round(float(edges[3] / edges[-1]), 3), "cycle_ms": round(float(edges[-1]) * 1000 / sg.FPS), "beats": beats}


@dataclass
class Description:
    """The measured murmur of one recording."""
    beats: int
    excess_db: float          # systole above the quiet level of the cycle, dB
    vs_tones_db: float        # the murmur's energy against the louder heart tone, dB (0 dB: as loud as the tone)
    thirds: tuple             # excess energy in the early, mid and late third of systole (dB)
    peak_at: float            # where in systole the excess peaks, 0 (just after S1) .. 1 (just before S2)
    rise: float               # slope of the excess over the first half of systole, dB per systole
    fall: float               # slope over the second half
    pitch_hz: float           # spectral centroid of the excess
    flatness: float           # spectral flatness of the excess: 1 noise-like (harsh), 0 tonal
    diastole_excess_db: float # the same excess in diastole: diastolic murmurs, or noise that is everywhere
    murmur_prob: float | None # mean murmur probability of the network over systole (if a network was used)
    bands: tuple = ()         # the excess in 8 bands from low to high (dB): the colour of the murmur
    peakiness: float = 0.0    # how much the excess gathers in a few bands (tonal, "blowing") rather than spreading ("harsh")

    def vector(self) -> np.ndarray:
        return np.array([self.excess_db, self.vs_tones_db, *self.thirds, self.peak_at, self.rise, self.fall, np.log(self.pitch_hz + 1),
                         self.flatness, self.diastole_excess_db, self.murmur_prob if self.murmur_prob is not None else 0.0,
                         *self.bands, self.peakiness])


NAMES = ["excess_db", "vs_tones_db", "early_db", "mid_db", "late_db", "peak_at", "rise", "fall", "log_pitch", "flatness", "diastole_db",
         "murmur_prob", *[f"band{i}_db" for i in range(8)], "peakiness"]


def describe(avg: np.ndarray, mprof: np.ndarray | None, n_beats: int) -> Description | None:
    """Measurements of the average beat [mel, PHASES] (log10 power)."""
    if n_beats < 3 or not np.isfinite(avg).all():
        return None
    db = 10 * avg                                                        # log10 power -> dB
    energy = 10 * np.log10(np.power(10.0, avg).sum(0) + 1e-12)          # dB per phase bin, all bands
    s1, sys, s2, dia = (slice(EDGES[i], EDGES[i + 1]) for i in range(4))
    quiet = np.percentile(energy[dia], 20)                               # the quiet level: the calm part of diastole
    excess = energy - quiet
    sys_ex = excess[sys]
    thirds = tuple(float(np.mean(sys_ex[i * 8:(i + 1) * 8])) for i in range(3))
    tones = max(np.max(energy[s1]), np.max(energy[s2]))
    murmur_db = 10 * np.log10(np.mean(np.power(10.0, energy[sys][4:-4] / 10)) + 1e-12)   # the middle of systole, away from the tones
    half = len(sys_ex) // 2
    x = np.linspace(0, 1, half)
    rise = float(np.polyfit(x, sys_ex[:half], 1)[0])
    fall = float(np.polyfit(x, sys_ex[half:], 1)[0])
    # the spectrum of the excess: systole's bands above the same bands in calm diastole
    calm = np.percentile(db[:, dia], 20, axis=1)
    spec_ex = np.clip(np.mean(db[:, sys][:, 4:-4], axis=1) - calm, 0, None)
    hz = mel_centres()
    w = np.power(10.0, spec_ex / 10) - 1
    pitch = float((w * hz).sum() / (w.sum() + 1e-9)) if w.sum() > 0 else float(hz.mean())
    pw = np.power(10.0, np.mean(db[:, sys][:, 4:-4], axis=1) / 10)
    flat = float(np.exp(np.mean(np.log(pw + 1e-12))) / (np.mean(pw) + 1e-12))
    bands = tuple(float(b.mean()) for b in np.array_split(spec_ex, 8))
    peak = float(np.max(spec_ex) / (np.mean(spec_ex) + 1e-6)) if spec_ex.max() > 0 else 0.0
    return Description(beats=n_beats, excess_db=float(np.mean(sys_ex[4:-4])), vs_tones_db=float(murmur_db - tones), thirds=thirds,
                       peak_at=float(np.argmax(sys_ex) / (len(sys_ex) - 1)), rise=rise, fall=fall, pitch_hz=pitch, flatness=flat,
                       diastole_excess_db=float(np.mean(excess[dia][4:-4])),
                       murmur_prob=float(np.mean(mprof[sys])) if mprof is not None else None, bands=bands, peakiness=peak)


def describe_recording(x: np.ndarray, states: np.ndarray, murmur: np.ndarray | None = None) -> Description | None:
    spec = spectrogram(x)
    n = min(spec.shape[1], len(states))
    avg, mprof, k = average_beat(spec[:, :n], states[:n], None if murmur is None else murmur[:n])
    return describe(avg, mprof, k)
