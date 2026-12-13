"""The segmentation checked against the ECG: HFrEF recorded every adult's ECG together with the sound (620 people, 4 points x 30 s). The
pulse from the beats found in the sound is compared with the pulse of the ECG, and the beat-to-beat variation with the ECG's
irregular rhythm (atrial fibrillation and others): an external check on adults, on another device, against a different instrument.

    python -m cardio.segment_hfref --root data --model runs/segmentation/baseline_model.pkl
"""
import argparse
import os
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import segment as sg
from .dsp import load


MODEL = None


def start(model_path: str) -> None:
    """Once per worker: the logistic baseline (a .pkl) or SegNet's fold networks (a folder)."""
    global MODEL
    p = Path(model_path)
    if p.is_dir():
        import torch
        torch.set_num_threads(1)
        from .auscultation import SegNetEnsemble
        n = int(os.environ.get("HEARTAPI_SEGNETS", "1"))           # as the server: one network unless asked for more
        MODEL = SegNetEnsemble.load(sorted(p.glob("fold*/model.pt"))[:n])
    else:
        with open(p, "rb") as f:
            MODEL = pickle.load(f)


def one(item) -> dict:
    rec_id, wav = item
    x = load(wav)
    post = MODEL(x)[0] if callable(MODEL) and not hasattr(MODEL, "predict_proba") else MODEL.predict_proba(sg.with_context(sg.envelopes(x)))
    info = sg.summary(sg.decode(post, min_cycle=sg.ADULT_MIN_CYCLE))
    return {"rec_id": rec_id, **info}


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--model", type=Path, default=Path("runs/segmentation/baseline_model.pkl"), help="a .pkl baseline or a SegNet folder")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--out", type=Path, default=Path("runs/segmentation"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    m = pd.read_csv(a.root / "adult_manifest.csv")
    files = {p.name: p for p in a.root.rglob("*_PCG.wav")}
    m["wav"] = [files.get(Path(str(p).replace("\\", "/")).name) for p in m.path]
    m = m[m.wav.notna()]
    with sg.pool(a.workers, start, (str(a.model),)) as ex:
        got = pd.DataFrame(ex.map(one, [(r.rec_id, r.wav) for r in m.itertuples()], chunksize=8))
    t = m.merge(got, on="rec_id")
    a.out.mkdir(parents=True, exist_ok=True)
    t.drop(columns=["wav"]).to_csv(a.out / f"hfref_recordings{a.tag}.csv", index=False)     # saved before any metric: the decoding is the slow part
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
    person.to_csv(a.out / f"hfref_people{a.tag}.csv")
    (a.out / f"hfref_report{a.tag}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
