"""An unfamiliar stethoscope made to sound like a familiar one, without labels and without training.

A stethoscope or a phone colours the sound: it lifts some frequencies and loses others. On a home-made one (children of Bangladesh) the
band 120-260 Hz, where murmurs live, stands out, and the served network heard "signs" in 22 of 23 healthy children. Here the long-term
spectrum of a recording, in eight bands, is moved to the mean spectrum of the training set it is closest to (CirCor and ZCHSound differ
by 30 dB at the top), by one smooth filter for the whole recording. What happens inside a beat, and between systole and diastole, stays.

The danger: a murmur is a part of the spectrum too, and a filter that hides the device may hide the murmur. So the study asks, with the rule
written before it (ml/docs/device.md): out of fold, on everybody, does it cost anything on the familiar stethoscopes, and does it help on
made-up unfamiliar ones (a random smooth response of +-20 dB per child; the training knew +-12 dB)?

  python -m cardio.equalize study --root data --run <run with fold*/model.pt> --out runs/device --folds 0
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SAMPLE_RATE

EDGES_HZ = (25, 50, 80, 120, 180, 260, 400, 600, 800)
CENTRES_HZ = np.sqrt(np.array(EDGES_HZ[:-1]) * np.array(EDGES_HZ[1:]))
MAX_DB = 25.0
FOREIGN_DB = 20.0


def bands_db(x: np.ndarray) -> np.ndarray:
    """Share of the recording's power in each band, dB."""
    p = np.abs(np.fft.rfft(np.asarray(x, np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    b = np.array([p[(f >= a) & (f < c)].sum() for a, c in zip(EDGES_HZ, EDGES_HZ[1:])])
    return 10 * np.log10(b / (b.sum() + 1e-20) + 1e-9)


def shape(x: np.ndarray, gain_db: np.ndarray, at_hz: np.ndarray = CENTRES_HZ) -> np.ndarray:
    """One smooth filter: gain_db at the frequencies at_hz, straight lines over log frequency between them."""
    f = np.maximum(np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE), 1.0)
    gain = np.interp(np.log(f), np.log(at_hz), gain_db)
    return np.fft.irfft(np.fft.rfft(np.asarray(x, np.float64)) * 10 ** (gain / 20), len(x)).astype(np.float32)


@dataclass
class Equalizer:
    """The training sets' mean spectra and how much their own recordings vary around them."""
    names: list[str]
    mean: np.ndarray            # [sets, bands]
    precision: np.ndarray       # [sets, bands, bands]
    limit: np.ndarray           # 99% of the set's own recordings are closer than this

    @classmethod
    def fit(cls, spectra: dict[str, np.ndarray]) -> "Equalizer":
        names, mean, precision, limit = sorted(spectra), [], [], []
        for n in names:
            v = np.asarray(spectra[n], float)
            m, s = v.mean(axis=0), np.linalg.pinv(np.cov(v.T) + 1e-2 * np.eye(v.shape[1]))
            mean.append(m)
            precision.append(s)
            limit.append(np.quantile(np.sqrt(np.einsum("ij,jk,ik->i", v - m, s, v - m)), 0.99))
        return cls(names, np.array(mean), np.array(precision), np.array(limit))

    def distance(self, v: np.ndarray) -> np.ndarray:
        """Distance to every set, in units of its 99% limit: above 1 for all of them means an unfamiliar sound."""
        d = v - self.mean
        return np.sqrt(np.einsum("ij,ijk,ik->i", d, self.precision, d)) / self.limit

    def __call__(self, x: np.ndarray) -> np.ndarray:
        v = bands_db(x)
        return shape(x, np.clip(self.mean[int(np.argmin(self.distance(v)))] - v, -MAX_DB, MAX_DB))

    def save(self, f: Path) -> None:
        f.write_text(json.dumps({"names": self.names, "mean": self.mean.tolist(), "precision": self.precision.tolist(), "limit": self.limit.tolist(),
                                 "edges_hz": EDGES_HZ}))

    @classmethod
    def load(cls, f: Path) -> "Equalizer":
        d = json.loads(f.read_text())
        if tuple(d["edges_hz"]) != EDGES_HZ:
            raise ValueError(f"{f}: made for other bands")
        return cls(d["names"], *(np.array(d[k]) for k in ("mean", "precision", "limit")))


def foreign(x: np.ndarray, person: str) -> np.ndarray:
    """A made-up stethoscope, the same for all recordings of a person: a random smooth response, stronger than any the training knew."""
    import hashlib
    rng = np.random.default_rng(int(hashlib.sha1(("stethoscope " + person).encode()).hexdigest()[:8], 16))
    return shape(x, rng.uniform(-FOREIGN_DB, FOREIGN_DB, 8), np.geomspace(25, 800, 8))


# ---------- the study

def study(a) -> None:
    import torch
    from . import metrics
    from .model import HeartNet
    from .train import load_signals, predict, read_manifest
    a.out.mkdir(parents=True, exist_ok=True)
    m = read_manifest(a.root)
    m = m[m.fold != "test"].reset_index(drop=True)                 # the locked test stays locked
    if a.people:
        m = m[m.patient.isin(m.drop_duplicates("patient").groupby(["dataset", "fold", "pathology"]).head(a.people).patient)].reset_index(drop=True)
    signals = load_signals(m, a.root)
    spectra = {r: bands_db(x) for r, x in signals.items()}
    for k in a.folds:
        own = m.fold == str(k)
        eq = Equalizer.fit({d: np.stack([spectra[r] for r in g.rec_id]) for d, g in m[~own].groupby("dataset")})    # without the held-out people
        d = a.run / f"fold{k}"
        net = HeartNet(json.loads((d / "done.json").read_text())["backbone"])
        net.load_state_dict({n: v.float() if v.is_floating_point() else v for n, v in torch.load(d / "model.pt", map_location="cpu", weights_only=True).items()})
        net.frontend.fast = True
        net.eval()
        part, person = m[own], dict(zip(m.rec_id, m.patient))
        out = []
        for device in ("own", "foreign"):
            heard = {r: signals[r] if device == "own" else foreign(signals[r], person[r]) for r in part.rec_id}
            for equal in (False, True):
                t = metrics.patient_table(predict(net, part, {r: eq(x) if equal else x for r, x in heard.items()}, torch.device("cpu"), batch=64))
                out.append(t.reset_index().assign(device=device, equalized=equal))
                print(f"fold {k}: {device} stethoscope, equalized {equal}: done", flush=True)
        pd.concat(out).to_csv(a.out / f"device_fold{k}.csv", index=False)


def verdict(t: pd.DataFrame, alpha: float = 0.05, n: int = 2000) -> dict:
    """The rule of ml/docs/device.md on the study's answers. Thresholds always come from the other folds, on the own stethoscope, with the
    same processing as the answers they judge."""
    from sklearn.metrics import roc_auc_score
    from . import conformal as cf
    silent = (t.dataset == "circor") & (t.pathology == 1) & (t.patient_murmur != 1)              # ill without a murmur: nothing to hear
    t = t[~silent].assign(y=lambda v: v.pathology.astype(int), score=lambda v: v.logit)
    part = {(d, bool(e)): g.sort_values("patient").reset_index(drop=True) for (d, e), g in t.groupby(["device", "equalized"])}
    out, said = {}, {}
    for (device, equal), g in part.items():
        own, a = part["own", equal], np.zeros(len(g), int)
        for k in g.fold.unique():
            cal, held = own[own.fold != k], (g.fold == k).to_numpy()
            a[held] = cf.answer(g.score.to_numpy()[held], cf.thresholds(cal.score.to_numpy(), cal.y.to_numpy(), alpha))
        said[device, equal] = a
        j = cf.judge(g.score.to_numpy(), g.y.to_numpy(), a)
        out[f"{device}, {'equalized' if equal else 'as it is'}"] = {
            **{f"auroc_{d}": float(roc_auc_score(q.y, q.score)) for d, q in g.groupby("dataset")}, **{k: j[k] for k in ("missed_ill", "false_alarm", "unclear")}}
    y = part["own", True].y.to_numpy()
    rng, healthy = np.random.default_rng(0), np.flatnonzero(y == 0)
    false = lambda key, i: np.mean(said[key][i] == 1)
    d = [false(("foreign", True), i) - false(("foreign", False), i) for i in (rng.choice(healthy, len(healthy)) for _ in range(n))]
    a, b, f = out["own, as it is"], out["own, equalized"], out["foreign, equalized"]
    checks = {"own: AUROC not lower by more than 0.01": all(b[k] >= a[k] - 0.01 for k in a if k.startswith("auroc")),
              "own: missed and false alarms at most 5%": max(b["missed_ill"], b["false_alarm"]) <= 0.05,
              "own: unclear at most 2 points more": b["unclear"] <= a["unclear"] + 0.02,
              "foreign: fewer false alarms": float(np.percentile(d, 97.5)) < 0,
              "foreign: missed at most 5%": f["missed_ill"] <= 0.05}
    return {"children": int(len(y)), "ill": int(y.sum()), "answers": out, "foreign_false_alarm_change_ci95": np.percentile(d, [2.5, 97.5]).tolist(),
            "checks": {k: bool(v) for k, v in checks.items()}, "switched_on": bool(all(checks.values()))}


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("study")
    s.add_argument("--root", type=Path, default=Path("data"))
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    s.add_argument("--people", type=int, default=0, help="patients per dataset, fold and diagnosis (a trial run)")
    j = sub.add_parser("judge")
    j.add_argument("--out", type=Path, required=True, help="the folder with device_fold*.csv")
    a = p.parse_args()
    if a.command == "study":
        study(a)
        return
    files = sorted(a.out.rglob("device_fold*.csv"))
    r = verdict(pd.concat([pd.read_csv(f, dtype={"fold": str}, keep_default_na=False) for f in files]))
    print(pd.DataFrame(r["answers"]).T.round(3).to_string())
    print(json.dumps({k: v for k, v in r.items() if k != "answers"}, indent=1))
    (a.out / "device_report.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
