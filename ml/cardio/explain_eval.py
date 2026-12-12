"""Where in the heart cycle the children's network listens. Its attention over time (the weights of its attention pooling) is put on
CirCor's annotated cycle (S1, systole, S2, diastole) and compared between children with a systolic murmur and children without one.
If the network decides by the murmur, its attention gathers in systole exactly when a systolic murmur is there: evidence that it listens
to the right thing, not to the device or the room.

Every recording is listened to by the fold network that never saw it (out of fold). Enrichment of a phase = the share of attention in it
divided by the share of time it takes: 1 means "no preference".

    python -m cardio.explain_eval --root data --run models/children/children_student
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import segment as sg
from .config import WINDOW
from .dsp import load
from .model import HeartNet
from .segment_net import circor_folder, circor_patients, recordings
from .train import predict


def window_starts(n: int, hop: int) -> list[int]:
    if n < WINDOW:
        return [0]
    starts = list(range(0, n - WINDOW + 1, hop))
    return starts if starts[-1] == n - WINDOW else starts + [n - WINDOW]


def phase_mass(att: np.ndarray, n: int, states: np.ndarray, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Attention mass and step counts per phase (S1, systole, S2, diastole) over a recording's windows."""
    mass, count = np.zeros(4), np.zeros(4)
    for row, s in zip(att, window_starts(n, hop)):
        t = s + (np.arange(len(row)) + 0.5) / len(row) * WINDOW
        f = (t // (20)).astype(int)                          # 2 kHz samples -> 10 ms frames
        ok = (f < len(states)) & (n >= WINDOW)
        ph = np.full(len(row), -1)
        ph[ok] = states[f[ok]]
        for p in range(4):
            sel = ph == p
            mass[p] += row[sel].sum()
            count[p] += sel.sum()
    return mass, count


def main() -> None:
    from .config import HOP
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--run", type=Path, default=Path("models/children/children_student"))
    ap.add_argument("--out", type=Path, default=Path("runs/explain"))
    a = ap.parse_args()
    folder = circor_folder(a.root)
    patients = circor_patients(folder)
    rec = recordings(a.root)
    rec["pid"] = [int(r.split("/")[1].split("_")[0]) for r in rec.rec_id]
    rec["location"] = [r.split("_")[1] for r in rec.rec_id]
    murmur = patients.Murmur.reindex(rec.pid).to_numpy()
    heard = [loc in str(patients.loc[p, "Murmur locations"]).split("+") for p, loc in zip(rec.pid, rec.location)]
    systolic = patients["Systolic murmur timing"].reindex(rec.pid).notna().to_numpy()
    rec["group"] = np.where((murmur == "Present") & np.array(heard) & systolic, "systolic murmur here",
                            np.where(murmur == "Absent", "no murmur", "other"))
    rec = rec[rec.group != "other"].reset_index(drop=True)
    rows = []
    for k in sorted(rec.fold.unique()):
        fold_dir = a.run / f"fold{k}"
        model = HeartNet(json.loads((fold_dir / "done.json").read_text())["backbone"])
        model.load_state_dict({n: v.float() for n, v in torch.load(fold_dir / "model.pt", map_location="cpu", weights_only=True).items()})
        model.eval()
        sub = rec[rec.fold == k]
        signals = {r.rec_id: load(r.wav) for r in sub.itertuples()}
        meta = pd.DataFrame([dict(rec_id=r, patient=r, group=r, dataset="", source="", stratum="", location="", diagnosis="", fold="",
                                  patient_murmur=-1, murmur=-1, pathology=0, type=-1, weight=1.0) for r in signals])
        attention: dict = {}
        predict(model, meta, signals, torch.device("cpu"), attention=attention)
        for r in sub.itertuples():
            x = signals[r.rec_id]
            states = sg.circor_labels(r.wav.with_suffix(".tsv"), len(x) // 20)
            mass, count = phase_mass(np.asarray(attention[r.rec_id]), len(x), states, HOP)
            if count.sum() == 0:
                continue
            rows.append({"rec_id": r.rec_id, "pid": r.pid, "group": r.group, **{f"mass_{s}": m for s, m in zip(sg.STATES, mass)},
                         **{f"count_{s}": c for s, c in zip(sg.STATES, count)}})
        print(f"fold {k}: {len(sub)} recordings", flush=True)
    t = pd.DataFrame(rows)
    report = {}
    rng = np.random.default_rng(0)
    for g, d in t.groupby("group"):
        def enrich(dd):
            m = dd[[f"mass_{s}" for s in sg.STATES]].sum().to_numpy()
            c = dd[[f"count_{s}" for s in sg.STATES]].sum().to_numpy()
            return (m / m.sum()) / (c / c.sum())
        est = enrich(d)
        pids = d.pid.unique()
        boots = np.array([enrich(d[d.pid.isin(rng.choice(pids, len(pids)))]) for _ in range(500)])
        report[g] = {"recordings": int(len(d)), "children": int(len(pids)),
                     **{s: {"enrichment": float(est[i]), "ci95": [float(np.quantile(boots[:, i], 0.025)), float(np.quantile(boots[:, i], 0.975))]}
                        for i, s in enumerate(sg.STATES)}}
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "attention_phases.csv", index=False)
    (a.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
