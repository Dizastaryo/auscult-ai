"""Models behind the API. Every number is computed by the same functions the evaluation used (cardio.train.predict, cardio.metrics,
cardio.adult_eval, cardio.rhythm), so the thresholds tuned there hold here.

MODELS_DIR layout; a missing part makes its answer unavailable, the rest keeps working:
  children/<run>/metrics.json, types.json, fold*/model.pt + done.json      the chosen children network (e.g. m2d_zoom)
  adults/rhythm/rhythm_model.json                                          rhythm and pulse (plain numbers)
  adults/pump/<run>/metrics.json, fold*/model.pt + done.json               pump function, when trained
"""
import hashlib
import json
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cardio import adult_eval, metrics, rhythm, train
from cardio.adult_train import predict as adult_predict
from cardio.config import HOP, IGNORE, TYPES, WINDOW
from cardio.model import FRAME_HOP, AdultNet, Frontend, HeartNet

from .schemas import AdultResult, ChildResult, Defect, Pulse, Pump, Rhythm, Zone

BINS = 100
ZONES = {0: Zone.no_signs, 1: Zone.signs, 2: Zone.unclear}
CPU = torch.device("cpu")
log = logging.getLogger("heartapi.engine")


class ModelError(RuntimeError):
    pass


def _folds(run: Path) -> list[Path]:
    return sorted(d for d in run.glob("fold*") if (d / "model.pt").exists() and (d / "done.json").exists())


def _load(cls, fold_dir: Path):
    m = cls(json.loads((fold_dir / "done.json").read_text())["backbone"])
    m.load_state_dict({k: v.float() for k, v in torch.load(fold_dir / "model.pt", map_location="cpu", weights_only=True).items()})
    return m.eval()


class SharedFrontend(torch.nn.Module):
    """The spectrograms have no trained weights (Frontend holds fixed buffers only), so all fold networks of a model would compute the
    same ones from the same windows. They are computed once (through the FFT, equal to the convolution up to rounding) and handed to
    the other networks from a small cache keyed by the windows' bytes."""

    def __init__(self, frontend: Frontend, size: int = 64):
        super().__init__()
        self.inner, self.size = frontend, size
        self.inner.fast = True
        self.cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        key = (tuple(x.shape), hashlib.blake2b(x.detach().contiguous().numpy().tobytes(), digest_size=16).digest())
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        out = self.inner(x)
        self.cache[key] = out
        if len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return out


def optimize(m) -> None:
    """The image part of a network compiled for CPU inference (BatchNorm folded into the convolutions, oneDNN kernels): about three
    times faster, equal up to rounding (1e-5). If this torch cannot do it, the network stays as it was."""
    if os.environ.get("HEARTAPI_OPTIMIZE", "1") == "0" or not isinstance(m.frontend, (Frontend, SharedFrontend)):
        return
    try:
        part = torch.nn.Sequential(m.norm, m.backbone).eval()
        example = torch.zeros(2, 3, int(m.frontend.fb.shape[1] if isinstance(m.frontend, Frontend) else m.frontend.inner.fb.shape[1]), WINDOW // FRAME_HOP)
        m.backbone = torch.jit.optimize_for_inference(torch.jit.trace(part, example))
        m.norm = torch.nn.Identity()
    except Exception as e:  # noqa: BLE001 - any failure means: keep the plain network
        log.warning("network not optimized: %s", e)


def share_frontend(models: list) -> None:
    """One SharedFrontend for networks whose spectrograms are identical (the same fixed Frontend settings)."""
    shared: dict[tuple, SharedFrontend] = {}
    for m in models:
        f = m.frontend
        if not isinstance(f, Frontend):
            continue                                   # M2D's native spectrogram: left as it is
        key = (int(f.fb.shape[1]),)
        shared.setdefault(key, SharedFrontend(f))
        m.frontend = shared[key]


def conformal(run: Path) -> dict | None:
    """conformal.json next to a model (cardio.conformal --export): the answer with a guarantee. If it is there, its two thresholds
    decide the zone instead of the model's own: "no signs" is said to someone ill at most alpha of the time (checked on the children's
    locked test: 3.5% at alpha 0.05)."""
    f = run / "conformal.json"
    return json.loads(f.read_text()) if f.exists() else None


def conformal_zone(score: float, c: dict) -> Zone:
    signs, none = score >= c["signs_from"], score <= c["none_until"]
    return Zone.signs if signs and not none else Zone.no_signs if none and not signs else Zone.unclear


def _run(root: Path) -> Path | None:
    """The one trained run under root. Several would make the choice implicit, so that is an error."""
    runs = [d for d in sorted(root.iterdir()) if d.is_dir() and (d / "metrics.json").exists() and _folds(d)] if root.is_dir() else []
    if len(runs) > 1:
        raise ModelError(f"{root}: several trained runs {[r.name for r in runs]}, keep only the chosen one")
    return runs[0] if runs else None


def window_starts(n: int) -> list[int]:
    """Start of every window of cardio.dsp.windows, in samples of the original (untiled) signal."""
    if n < WINDOW:
        return [0]
    starts = list(range(0, n - WINDOW + 1, HOP))
    return starts if starts[-1] == n - WINDOW else starts + [n - WINDOW]


def attention_map(att: np.ndarray, n: int) -> list[float]:
    """Attention of every window [W, T] put back on the time axis of the recording: BINS values, 0..1."""
    acc, hit = np.zeros(BINS), np.zeros(BINS)
    for row, s in zip(att, window_starts(n)):
        t = (s + (np.arange(len(row)) + 0.5) / len(row) * WINDOW) % max(n, 1)       # a short recording is tiled inside the window
        b = np.minimum((t / max(n, 1) * BINS).astype(int), BINS - 1)
        np.add.at(acc, b, row)
        np.add.at(hit, b, 1)
    m = np.where(hit > 0, acc / np.maximum(hit, 1), 0.0)
    return [round(float(v), 3) for v in (m / m.max() if m.max() > 0 else m)]


def _child_rows(keys) -> pd.DataFrame:
    """What cardio.train.predict expects; everything diagnosis-related is unknown at inference."""
    return pd.DataFrame([dict(rec_id=k, patient="p", group="p", dataset="", source="", stratum="", location="", diagnosis="", fold="",
                              patient_murmur=IGNORE, murmur=IGNORE, pathology=0, type=IGNORE, weight=1.0) for k in keys])


@dataclass
class Children:
    name: str
    models: list[HeartNet]
    calibration: dict
    named: list[str]
    quality: dict
    guarantee: dict | None = None

    @classmethod
    def load(cls, root: Path, networks: int | None = None) -> "Children | None":
        """networks: how many fold networks to use (all by default). Each one costs the same time; the locked test measured all five."""
        run = _run(root)
        if run is None:
            return None
        res = json.loads((run / "metrics.json").read_text())
        types = json.loads((run / "types.json").read_text()) if (run / "types.json").exists() else {"named_defects": []}
        quality = {ds: {k: round(d[k]["value"], 3) for k in ("auroc", "sensitivity", "specificity") if k in d} for ds, d in res["oof"]["datasets"].items()}
        folds = _folds(run)[:networks]
        nets = [_load(HeartNet, d) for d in folds]
        share_frontend(nets)
        for n in nets:
            optimize(n)
        return cls(f"children/{run.name}x{len(folds)}", nets, res["calibration"], types["named_defects"], quality, conformal(run))

    def __call__(self, signals: dict[str, np.ndarray]) -> tuple[ChildResult, dict[str, list[float]]]:
        rows, windows = _child_rows(signals), {}
        tables = [metrics.patient_table(train.predict(m, rows, signals, CPU, attention=windows if i == 0 else None)) for i, m in enumerate(self.models)]
        t = metrics.apply(metrics.ensemble_table(tables), self.calibration).iloc[0]
        verdict = conformal_zone(float(t.score), self.guarantee) if self.guarantee else ZONES[int(t.zone)]
        defect = None
        if verdict == Zone.signs:
            p = np.array([t[f"p_{k}"] for k in TYPES])
            best = TYPES[int(p.argmax())]
            defect = Defect(code=best if best in self.named else "other", probability=round(float(p.max() / p.sum()), 3))
        att = {k: attention_map(windows[k], len(x)) for k, x in signals.items()}
        signs_from = max(self.guarantee["signs_from"], self.guarantee["none_until"]) if self.guarantee else self.calibration["main"]
        return ChildResult(verdict=verdict, score=round(float(t.score), 3), threshold=round(float(signs_from), 3),
                           murmur_probability=round(float(t.p_present), 3),
                           unreadable_probability=round(float(t.p_unknown), 3), defect=defect), att


@dataclass
class RhythmModel:
    p: dict
    name: str = "adults/rhythm"

    @classmethod
    def load(cls, root: Path) -> "RhythmModel | None":
        f = root / "rhythm_model.json"
        return cls(json.loads(f.read_text())) if f.exists() else None

    def __call__(self, signals: dict[str, np.ndarray]) -> tuple[Rhythm, Pulse]:
        f = rhythm.person_features(pd.DataFrame([{"patient": "p", **rhythm.sound_rhythm(x)} for x in signals.values()])).iloc[0]
        p = self.p
        z = (f[p["features"]].to_numpy(dtype=float) - np.array(p["mean"])) / np.array(p["scale"])
        prob = float(1 / (1 + np.exp(-(z @ np.array(p["coef"]) + p["intercept"]))))
        verdict = "irregular" if prob >= p["irregular_from"] else "unclear" if prob >= p["unclear_from"] else "regular"
        ok = verdict == "regular" and f.best >= p["pulse_strength"] and np.isfinite(f.bpm)
        bpm = round(float(f.bpm)) if ok else None
        flag = None if bpm is None else "slow" if bpm < 50 else "fast" if bpm > 100 else None
        return Rhythm(verdict=verdict, probability=round(prob, 3)), Pulse(bpm=bpm, flag=flag)


@dataclass
class PumpModel:
    name: str
    models: list[tuple[str, AdultNet]]
    head: dict
    scales: dict
    quality: dict
    guarantee: dict | None = None

    @classmethod
    def load(cls, root: Path) -> "PumpModel | None":
        run = _run(root)
        if run is None:
            return None
        res = json.loads((run / "metrics.json").read_text())
        models = [(d.name.removeprefix("fold"), _load(AdultNet, d)) for d in _folds(run)]
        share_frontend([m for _, m in models])
        for _, m in models:
            optimize(m)
        if missing := [k for k, _ in models if k not in res["scales"]]:
            raise ModelError(f"{run}: no scale for folds {missing}")
        quality = {"auroc": round(res["oof"]["auroc"]["value"], 3)} if "oof" in res else {}
        return cls(f"adults/{run.name}", models, res["head"], res["scales"], quality, conformal(run))

    def __call__(self, signals: dict[str, np.ndarray]) -> Pump:
        df = pd.DataFrame([dict(rec_id=k, patient="p", fold="", ef=np.nan, low=0, irregular=IGNORE, hr_ecg=np.nan, main_id=0) for k in signals])
        parts = [adult_eval.align(adult_predict(m, df, signals, CPU).set_index("patient").assign(fold=k), self.scales) for k, m in self.models]
        t = parts[0].copy()
        for c in adult_eval.X + adult_eval.RAW:
            t[c] = np.mean([p[c].to_numpy() for p in parts], axis=0)        # every network on one scale first, then the mean
        r = adult_eval.apply(t, self.head).iloc[0]
        verdict = conformal_zone(float(r.score), self.guarantee) if self.guarantee else ZONES[int(r.zone)]
        return Pump(verdict=verdict, score=round(float(r.score), 3), ef_estimate=round(float(np.clip(r.ef_pred, 0.05, 0.85)), 2))


@dataclass
class Engine:
    children: Children | None
    rhythm: RhythmModel | None
    pump: PumpModel | None
    auscultation: object | None = None        # cardio.auscultation: beats, pulse and the murmur's loudness

    @classmethod
    def load(cls, models_dir: Path, networks: int | None = None) -> "Engine":
        from cardio.auscultation import Auscultation
        torch.set_grad_enabled(False)
        return cls(Children.load(models_dir / "children", networks), RhythmModel.load(models_dir / "adults" / "rhythm"),
                   PumpModel.load(models_dir / "adults" / "pump"), Auscultation.load(models_dir / "auscultation"))

    def versions(self) -> dict[str, str]:
        parts = {"children": self.children, "adult_rhythm": self.rhythm, "adult_pump": self.pump, "auscultation": self.auscultation}
        return {k: v.name for k, v in parts.items() if v is not None}

    def child(self, signals) -> tuple[ChildResult, dict[str, list[float]]]:
        return self.children(signals)

    def adult(self, signals) -> AdultResult:
        r, p = self.rhythm(signals)
        pump = self.pump(signals) if self.pump is not None else Pump(verdict=Zone.not_available)
        return AdultResult(rhythm=r, pulse=p, pump=pump)
