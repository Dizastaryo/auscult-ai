"""The segmentation checked against the ECG: HFrEF recorded every adult's ECG together with the sound (620 people, 4 points x 30 s). The
pulse from the beats found in the sound is compared with the pulse of the ECG, and the beat-to-beat variation with the ECG's
irregular rhythm (atrial fibrillation and others): an external check on adults, on another device, against a different instrument.

    python -m cardio.segment_hfref --root data --model runs/segmentation/baseline_model.pkl
"""
import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import segment as sg
from .dsp import load


def one(item) -> dict:
    rec_id, wav, model_path = item
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    x = load(wav)
    post = model.predict_proba(sg.with_context(sg.envelopes(x)))
    info = sg.summary(sg.decode(post))
    return {"rec_id": rec_id, **info}


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--model", type=Path, default=Path("runs/segmentation/baseline_model.pkl"))
    ap.add_argument("--out", type=Path, default=Path("runs/segmentation"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    m = pd.read_csv(a.root / "adult_manifest.csv")
    files = {p.name: p for p in a.root.rglob("*_PCG.wav")}
    m["wav"] = [files.get(Path(str(p).replace("\\", "/")).name) for p in m.path]
    m = m[m.wav.notna()]
    with ProcessPoolExecutor(a.workers) as ex:
        got = pd.DataFrame(ex.map(one, [(r.rec_id, r.wav, a.model) for r in m.itertuples()], chunksize=8))
    t = m.merge(got, on="rec_id")
    a.out.mkdir(parents=True, exist_ok=True)
    t.drop(columns=["wav"]).to_csv(a.out / "hfref_recordings.csv", index=False)     # saved before any metric: the decoding is the slow part
    person = t.groupby("patient").agg(hr_ecg=("hr_ecg", "first"), irregular=("irregular", "first"), bpm=("bpm", "median"),
                                      rr_cv=("rr_cv", "median"), beats=("beats", "sum"))
    ok = person.bpm.notna()
    err = (person.bpm[ok] - person.hr_ecg[ok]).abs()
    report = {"people": int(len(person)), "with_pulse": int(ok.sum()),
              "pulse_abs_error_median": float(err.median()), "pulse_within_5_bpm": float((err <= 5).mean()),
              "irregular_people": int((person.irregular == 1).sum()), "regular_people": int((person.irregular == 0).sum())}
    clear = person.irregular.isin([0, 1])          # -1: occasional extra beats or an unreadable ECG, neither regular nor irregular
    report["irregular_auroc_rr_cv"] = auroc(person.irregular[clear].to_numpy(), person.rr_cv[clear].to_numpy())
    report["reference"] = "the rhythm model of cardio.rhythm (autocorrelation, no beats): AUROC 0.989 against the ECG"
    person.to_csv(a.out / "hfref_people.csv")
    (a.out / "hfref_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
