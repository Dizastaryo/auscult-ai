"""Conformal prediction for the screening answer: instead of a hand-set "unclear" zone, a set of answers that comes with a guarantee.

The model gives each person a score (higher: more likely "signs"). On calibration people (out-of-fold, never the test) two thresholds
are taken, one per true class (Mondrian, class-conditional split conformal prediction: Vovk, Gammerman & Shafer 2005; Angelopoulos &
Bates, "Conformal prediction: a gentle introduction", 2023):
    t_signs = the floor(alpha * (n1 + 1))-th smallest score of the ill:    the answer "signs" stays possible when score >= t_signs
    t_none  = the ceil((1 - alpha) * (n0 + 1))-th smallest score of the healthy: "no signs" stays possible when score <= t_none
A person gets every answer still possible: one answer is said as it is, both are "unclear", none at all means a recording unlike the
calibration ones, also "unclear".
Guarantee, if new people are exchangeable with the calibration ones: P(the true answer is in the set | ill) >= 1 - alpha, and the same
among the healthy. So "no signs" is said to an ill person at most alpha of the time: a promise about missed illness that a threshold
picked by eye cannot give. The price is the share of "unclear", reported next to it.

    python -m cardio.conformal
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def thresholds(score: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, float]:
    """(t_signs, t_none) from calibration scores and truths (1 ill, 0 healthy)."""
    ill, healthy = np.sort(score[y == 1]), np.sort(score[y == 0])
    k1 = math.floor(alpha * (len(ill) + 1))                 # this many of the ill may fall below t_signs
    t_signs = -np.inf if k1 < 1 else float(ill[k1 - 1]) + 1e-12
    k0 = math.ceil((1 - alpha) * (len(healthy) + 1))
    t_none = np.inf if k0 > len(healthy) else float(healthy[k0 - 1])
    return t_signs, t_none


def answer(score: np.ndarray, t: tuple[float, float]) -> np.ndarray:
    """1 "signs", 0 "no signs", -1 "unclear" (both answers possible, or none)."""
    signs, none = score >= t[0], score <= t[1]
    return np.where(signs & ~none, 1, np.where(none & ~signs, 0, -1))


def judge(score: np.ndarray, y: np.ndarray, a: np.ndarray) -> dict:
    ill, healthy, clear = y == 1, y == 0, a != -1
    return {"n_ill": int(ill.sum()), "n_healthy": int(healthy.sum()),
            "covered_ill": float((a[ill] != 0).mean()), "covered_healthy": float((a[healthy] != 1).mean()),   # truth inside the set
            "missed_ill": float((a[ill] == 0).mean()), "false_alarm": float((a[healthy] == 1).mean()),
            "unclear": float((~clear).mean()),
            "sens_when_clear": float((a[ill & clear] == 1).mean()) if (ill & clear).any() else None,
            "spec_when_clear": float((a[healthy & clear] == 0).mean()) if (healthy & clear).any() else None}


def cross_answers(t: pd.DataFrame, alpha: float, group: str | None = None) -> np.ndarray:
    """Each fold is answered with thresholds from the other folds; `group`: separate thresholds per group (dataset, device)."""
    out = np.full(len(t), -2)
    for k in sorted(t.fold.unique()):
        held = (t.fold == k).to_numpy()
        for g in ([None] if group is None else t[group].unique()):
            gsel = np.ones(len(t), bool) if g is None else (t[group] == g).to_numpy()
            cal = ~held & gsel
            th = thresholds(t.score.to_numpy()[cal], t.y.to_numpy()[cal], alpha)
            sel = held & gsel
            out[sel] = answer(t.score.to_numpy()[sel], th)
    return out


def cross_conformal(t: pd.DataFrame, alpha: float, group: str | None = None) -> dict:
    """The guarantee checked: overall, and inside each dataset (a guarantee made on two devices need not hold on each)."""
    a = cross_answers(t, alpha, group)
    out = judge(t.score.to_numpy(), t.y.to_numpy(), a)
    if t.dataset.nunique() > 1:
        out["by_dataset"] = {d: judge(t.score.to_numpy()[m], t.y.to_numpy()[m], a[m]) for d in t.dataset.unique()
                             for m in [(t.dataset == d).to_numpy()]}
    return out


def children(root: Path) -> pd.DataFrame:
    """Children's student, out of fold: one score per person (the network's pooling), ill = needs echo (pathology among the audible:
    the silent CirCor diagnoses stay in, as in every evaluation)."""
    from .metrics import patient_table
    rec = pd.concat([pd.read_csv(f, dtype={"fold": str}, keep_default_na=False) for f in sorted(root.glob("fold*/oof.csv"))])
    t = patient_table(rec).reset_index()
    silent = (t.dataset == "circor") & (t.pathology == 1) & (t.patient_murmur != 1)       # ill without an audible murmur
    return pd.DataFrame({"patient": t.patient, "fold": t.fold, "dataset": t.dataset, "score": t.logit, "y": t.pathology.astype(int),
                         "silent": silent.to_numpy()})


def adults(root: Path) -> pd.DataFrame:
    t = pd.read_csv(root / "oof_scored.csv", dtype={"fold": str})
    return pd.DataFrame({"patient": t.patient, "fold": t.fold, "dataset": "hfref", "score": t.score, "y": t.low.astype(int)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/students"))
    ap.add_argument("--out", type=Path, default=Path("runs/conformal"))
    a = ap.parse_args()
    report = {}
    kids = children(a.runs / "children_student")
    tables = {"children_audible": kids[~kids.silent].reset_index(drop=True),      # what a stethoscope can hear
              "children_all_outcomes": kids,                                       # every diagnosis, the silent ones too
              "adults": adults(a.runs / "adults_student")}
    for name, t in tables.items():
        report[name] = {}
        for alpha in (0.05, 0.10, 0.20):
            report[name][f"alpha_{alpha:.2f}"] = {"pooled": cross_conformal(t, alpha)}
            if t.dataset.nunique() > 1:
                report[name][f"alpha_{alpha:.2f}"]["per_dataset"] = cross_conformal(t, alpha, group="dataset")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
