"""Our children's models scored exactly as the George B. Moody PhysioNet Challenge 2022 scored its entries (CirCor DigiScope):
  murmur   weighted accuracy over Present / Unknown / Absent (weights 5 / 3 / 1 by the true class) - the ranking metric; AUROC
  outcome  the Challenge cost per patient (algorithm 10, expert screening 25 + 397 r - 1718 r^2 + 11296 r^4 times n, treatment 10 000,
           a missed patient 50 000) - the ranking metric; AUROC
The formulas are those of the official evaluate_model.py (physionetchallenges/evaluation-2022). Decision thresholds are chosen on the
out-of-fold predictions only; the locked test (173 CirCor children of the same campaigns as the Challenge data) is scored once with
them. The Challenge's own test set is hidden, so a comparison with its leaderboard is close, not exact: the same population, another
draw of children.

  python -m cardio.challenge --run runs/robust/robust_student --test runs/robust/robust_student/pred_test.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import ABSENT, PRESENT, UNKNOWN
from .evaluate import oof_table
from .metrics import murmur_decision, tune_murmur, weighted_accuracy

# The official leaderboard, test set, first place (physionetchallenges.org/2022/results)
LEADERS = {"murmur": {"team": "HearHeart", "weighted_accuracy": 0.780, "auroc": 0.884},
           "outcome": {"team": "CUED_Acoustics", "cost": 11144, "auroc": 0.693}}


def cost_expert(m: float, n: float) -> float:
    r = m / n
    return (25 + 397 * r - 1718 * r ** 2 + 11296 * r ** 4) * n


def challenge_cost(y: np.ndarray, referred: np.ndarray) -> float:
    """Mean cost per patient: y 1 = abnormal outcome, referred 1 = the algorithm sends the child to an expert."""
    y, referred = np.asarray(y, bool), np.asarray(referred, bool)
    tp, fp, fn = (referred & y).sum(), (referred & ~y).sum(), (~referred & y).sum()
    n = len(y)
    return float((10 * n + cost_expert(tp + fp, n) + 10000 * tp + 50000 * fn) / n)


def murmur_auroc(t: pd.DataFrame) -> float:
    """Macro one-vs-rest AUROC over the three classes, as the Challenge computes it (Absent's score: 1 - Present - Unknown)."""
    y = t.patient_murmur.to_numpy()
    p = {PRESENT: t.p_present.to_numpy(), UNKNOWN: t.p_unknown.to_numpy(), ABSENT: 1 - t.p_present.to_numpy() - t.p_unknown.to_numpy()}
    return float(np.mean([roc_auc_score(y == k, p[k]) for k in (PRESENT, UNKNOWN, ABSENT) if 0 < (y == k).sum() < len(y)]))


def tune_cost(t: pd.DataFrame) -> float:
    s, y = t.score.to_numpy(), t.pathology.to_numpy()
    grid = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
    return float(min(grid, key=lambda g: challenge_cost(y, s >= g)))


def scores(t: pd.DataFrame, thr: dict, cut: float) -> dict:
    y = t.pathology.to_numpy()
    return {"murmur_weighted_accuracy": weighted_accuracy(t.patient_murmur.to_numpy(), murmur_decision(t, **thr)),
            "murmur_auroc": murmur_auroc(t), "outcome_cost": challenge_cost(y, t.score.to_numpy() >= cut),
            "outcome_auroc": float(roc_auc_score(y, t.score))}


def bootstrap(t: pd.DataFrame, thr: dict, cut: float, n: int = 2000, seed: int = 0) -> dict:
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n):
        d = t.iloc[rng.integers(0, len(t), len(t))]
        if d.pathology.nunique() == 2 and d.patient_murmur.nunique() == 3:
            draws.append(scores(d, thr, cut))
    point = scores(t, thr, cut)
    return {k: {"value": v, "ci95": [float(np.percentile([d[k] for d in draws], 2.5)), float(np.percentile([d[k] for d in draws], 97.5))]}
            for k, v in point.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="run with fold*/oof.csv: the thresholds are chosen here")
    p.add_argument("--test", type=Path, required=True, help="pred_test.csv of the same run (locked test, scored once)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    oof = oof_table(a.run)
    oof = oof[(oof.dataset == "circor") & (oof.patient_murmur >= 0)]
    if "score" not in oof:                                   # the run's own calibration turns logits into the reported score
        cal = json.loads((a.run / "metrics.json").read_text())["calibration"]
        oof = oof.assign(score=1 / (1 + np.exp(-(cal["a"] * oof.logit + cal["b"]))))
    thr, cut = tune_murmur(oof), tune_cost(oof)
    test = pd.read_csv(a.test, dtype={"fold": str}, keep_default_na=False)
    test = test[(test.dataset == "circor") & (test.patient_murmur >= 0)]
    report = {"run": str(a.run), "children": {"out_of_fold": int(len(oof)), "locked_test": int(len(test))},
              "thresholds": {"murmur": thr, "outcome_score": cut},
              "out_of_fold": scores(oof, thr, cut), "locked_test": bootstrap(test, thr, cut), "challenge_test_winners": LEADERS}
    print(json.dumps(report, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
