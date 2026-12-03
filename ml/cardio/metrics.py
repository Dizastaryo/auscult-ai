import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import ABSENT, PRESENT, UNKNOWN

WEIGHTS = {PRESENT: 5, UNKNOWN: 3, ABSENT: 1}  # George B. Moody Challenge 2022 murmur score


def weighted_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    w = np.select([y == c for c in WEIGHTS], list(WEIGHTS.values()))
    return float((w * (y == pred)).sum() / w.sum())


def uar(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of a binary probability."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean()) for k in range(bins) if (b == k).any()))


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def patient_table(rec: pd.DataFrame) -> pd.DataFrame:
    """One loud point is enough to suspect a murmur (max); poor quality must dominate on average (mean)."""
    return rec.groupby("patient").agg(group=("group", "first"), y=("patient_murmur", "first"), abnormal=("abnormal", "first"),
                                      p_present=("p_present", "max"), p_unknown=("p_unknown", "mean"), p_abnormal=("p_abnormal", "mean"))


def decide(t: pd.DataFrame, thr: dict) -> np.ndarray:
    pred = np.full(len(t), ABSENT)
    pred[(t.p_unknown >= thr["unknown"]).to_numpy()] = UNKNOWN
    pred[(t.p_present >= thr["present"]).to_numpy()] = PRESENT
    return pred


def tune_thresholds(t: pd.DataFrame) -> dict:
    """Only ever call this on out-of-fold development predictions."""
    y = t.y.to_numpy()
    grid = np.linspace(0.05, 0.95, 37)
    best = max((weighted_accuracy(y, decide(t, {"present": a, "unknown": b})), a, b) for a in grid for b in grid)
    return {"present": float(best[1]), "unknown": float(best[2])}


def report(t: pd.DataFrame, thr: dict) -> dict:
    y, pred = t.y.to_numpy(), decide(t, thr)
    known = y != UNKNOWN
    is_p, is_a = y == PRESENT, y == ABSENT
    return {"wacc": weighted_accuracy(y, pred), "uar": uar(y, pred),
            "sensitivity_present": float((pred[is_p] == PRESENT).mean()) if is_p.any() else float("nan"),
            "specificity_present": float((pred[is_a] != PRESENT).mean()) if is_a.any() else float("nan"),
            "unknown_rate": float((pred == UNKNOWN).mean()),
            "auroc_present": auroc(is_p[known], t.p_present.to_numpy()[known]),
            "ece_present": ece(is_p.astype(float), t.p_present.to_numpy()),
            "auroc_abnormal": auroc(t.abnormal.to_numpy(), t.p_abnormal.to_numpy())}


def bootstrap(t: pd.DataFrame, fn, n: int = 1000, seed: int = 0) -> dict:
    """95% CI, resampling people rather than rows."""
    rng = np.random.default_rng(seed)
    t = t.reset_index(drop=True)
    members = [np.asarray(ix) for ix in t.groupby("group").groups.values()]
    acc: dict[str, list] = {}
    for _ in range(n):
        ix = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        for k, v in fn(t.iloc[ix]).items():
            acc.setdefault(k, []).append(v)
    point = fn(t)
    return {k: {"value": point[k], "ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]} for k, v in acc.items()}
