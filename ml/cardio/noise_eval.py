"""Robustness of trained networks to household noise and speech: every child is judged by the fold model that never saw them (out of fold),
on their recordings with noise mixed in at 10, 5 and 0 dB. The noise is held out from everything: ESC-50 fold 5 and the FSDD speakers
george and lucas, which neither the foundation model's pre-training nor any network ever heard. The same noise for every network (seeded
by the recording), so differences are paired: a bootstrap over the same children.

  python -m cardio.noise_eval --root data --noise data/noise_heldout --runs old=runs/students/children_student new=runs/heart_student/children_student
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from . import dsp, metrics
from .evaluate import finished_folds
from .foundation import HELD_NOISE, unit
from .model import HeartNet
from .probe import bootstrap, noise_track, noisy
from .train import load_signals, predict, read_manifest

SNRS = (None, 10, 5, 0)


def clips(folder: Path, part: str = "test") -> list[np.ndarray]:
    """Noise recordings under `folder`: "test" the held-out ones (ESC-50 fold 5, FSDD george and lucas), "train" the others."""
    out = []
    dirs = [folder / d for d in ("esc50", "fsdd", "nonheart") if (folder / d).exists()] or [folder]   # never the heart recordings of a data root
    for p in sorted(q for d in dirs for q in d.rglob("*.wav")):
        if "__MACOSX" in p.parts or (HELD_NOISE.search(p.as_posix()) is not None) != (part == "test"):
            continue
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        c = dsp.condition(x.mean(axis=1), sr)
        if np.sqrt(np.mean(c.astype(np.float64) ** 2)) > 1e-4:
            out.append(unit(c))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--noise", type=Path, required=True, help="folder with noise recordings: only the held-out ones are used")
    p.add_argument("--runs", nargs="+", required=True, help="name=run folder with fold*/model.pt")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--patients", type=Path, help="a CSV with a 'patient' column: only these children")
    p.add_argument("--snrs", nargs="*", default=None, help="noise levels in dB ('clean' for none); default clean 10 5 0")
    a = p.parse_args()
    snrs = SNRS if a.snrs is None else tuple(None if v == "clean" else float(v) for v in a.snrs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = read_manifest(a.root)
    rec = m[m.fold != "test"].reset_index(drop=True)              # the locked test stays locked
    if a.patients:
        rec = rec[rec.patient.isin(set(pd.read_csv(a.patients).patient))].reset_index(drop=True)
    signals = load_signals(rec, a.root)
    noise = clips(a.noise)
    print(f"{len(noise)} noise clips, {len(rec)} recordings", flush=True)
    tracks = {r: noise_track(r, len(signals[r]), noise) for r in rec.rec_id}
    tables = {}
    for spec in a.runs:
        name, run = spec.split("=", 1)
        for d in finished_folds(Path(run)):
            k = d.name.replace("fold", "")
            net = HeartNet(json.loads((d / "done.json").read_text())["backbone"])
            net.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
            net.frontend.fast = True                                # the same spectrum through an FFT: much faster on a CPU
            net = net.to(device).eval()
            part = rec[rec.fold == k]
            for snr in snrs:
                sig = {r: signals[r] if snr is None else noisy(signals[r], tracks[r], snr) for r in part.rec_id}
                t = metrics.patient_table(predict(net, part, sig, device))
                tables.setdefault((name, snr), []).append(t)
        print(name, "done", flush=True)
    names = [s.split("=", 1)[0] for s in a.runs]
    if a.out:                                                       # the predictions, so the statistics can be redone without the networks
        a.out.mkdir(parents=True, exist_ok=True)
        pd.concat([pd.concat(v).assign(run=k[0], noise="clean" if k[1] is None else f"{k[1]:g}dB") for k, v in tables.items()]).to_csv(
            a.out / "noise_predictions.csv")
    report, rows = {}, []
    for snr in snrs:
        label = "clean" if snr is None else f"{snr:g}dB"
        joined = {n: pd.concat(tables[(n, snr)]).sort_index() for n in names}           # one row per patient
        base = joined[names[0]]
        for ds in ("circor", "zchsound"):
            sel = base.dataset == ds
            if ds == "circor":
                sel &= base.weight > 0                             # children whose disease can be heard, the product question
            y = base.pathology[sel].to_numpy()
            preds = {n: joined[n].loc[base.index[sel], "logit"].to_numpy() for n in names}
            r = bootstrap(y, preds, base.group[sel].to_numpy(), a.bootstrap)      # linked records of one child resampled together
            report[f"{ds} {label}"] = r
            rows.append({"set": ds, "noise": label, **{n: round(r["auroc"][n]["value"], 3) for n in names},
                         **{d: f"{v['value']:+.3f} [{v['ci95'][0]:+.3f}; {v['ci95'][1]:+.3f}]" for d, v in r["difference"].items()}})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.out / "noise_table.csv", index=False)
        (a.out / "noise_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
