import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import ABSENT, PRESENT, TYPES, UNKNOWN

WEIGHTS = {PRESENT: 5, UNKNOWN: 3, ABSENT: 1}  # George B. Moody Challenge 2022 murmur score
GRID = np.linspace(0.02, 0.98, 97)
FIRST = ["dataset", "source", "stratum", "group", "diagnosis", "fold", "patient_murmur", "pathology", "type", "weight"]
PROBS = ["p_present", "p_unknown", *(f"p_{t}" for t in TYPES)]


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def rate(hit: np.ndarray) -> float:
    return float(np.mean(hit)) if len(hit) else float("nan")


def weighted_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    w = np.select([y == c for c in WEIGHTS], list(WEIGHTS.values()))
    return float((w * (y == pred)).sum() / w.sum())


def patient_table(rec: pd.DataFrame) -> pd.DataFrame:
    """Recordings -> patients, with the pooling the network was trained with (model.pool)."""
    def pool(d):
        z, r = d.logit.to_numpy(), float(d.sharpness.iloc[0])
        return (logsumexp(r * z) - np.log(len(z))) / r

    g = rec.groupby("patient")
    t = g[FIRST].first()
    t["logit"] = g[["logit", "sharpness"]].apply(pool)
    t["p_present"], t["p_unknown"] = g.p_present.max(), g.p_unknown.mean()
    for k in TYPES:
        t[f"p_{k}"] = g[f"p_{k}"].mean()
    return t


def ensemble_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    out = tables[0].copy()
    for c in ("logit", *PROBS):
        out[c] = np.mean([t.loc[out.index, c] for t in tables], axis=0)
    return out


# ---- calibration and thresholds: only ever on out-of-fold predictions -----------------------------------------------

def cell_weights(t: pd.DataFrame) -> np.ndarray:
    """Every dataset counts the same, healthy and ill count the same inside it."""
    n = t.groupby(["dataset", "pathology"]).logit.transform("size")
    return (1 / n).to_numpy()


def tune(t: pd.DataFrame) -> dict:
    """Platt scaling + three thresholds on the calibrated score: main (best balanced accuracy), low (sensitivity 90%), high (specificity 90%).
    Below low: no signs. Above high: signs of pathology. Between: the answer is "unclear, repeat or see a doctor".
    Patients whose disease cannot be heard do not move the thresholds; they are still reported."""
    t = t[t.weight > 0]
    y, w = t.pathology.to_numpy(), cell_weights(t)
    lr = LogisticRegression(C=1e3).fit(t[["logit"]].to_numpy(), y, sample_weight=w / w.mean())
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    s = expit(a * t.logit.to_numpy() + b)

    def share(mask, hit):
        return (w[mask] * hit[mask]).sum() / w[mask].sum()

    sens = np.array([share(y == 1, s >= c) for c in GRID])
    spec = np.array([share(y == 0, s < c) for c in GRID])
    low = GRID[sens >= 0.9].max() if (sens >= 0.9).any() else GRID[0]
    high = GRID[spec >= 0.9].min() if (spec >= 0.9).any() else GRID[-1]
    main = float(GRID[int(np.argmax(sens + spec))])
    if low > high:      # separation good enough that no unclear zone is needed
        low = high = main
    return {"a": a, "b": b, "main": main, "low": float(low), "high": float(high)}


def apply(t: pd.DataFrame, cal: dict) -> pd.DataFrame:
    s = expit(cal["a"] * t.logit + cal["b"])
    return t.assign(score=s, positive=s >= cal["main"], zone=np.select([s < cal["low"], s >= cal["high"]], [0, 1], 2))


def crossfit(t: pd.DataFrame) -> pd.DataFrame:
    """Scores and decisions of every fold come from calibration on the other folds: nobody influences their own threshold."""
    folds = sorted(t.fold.unique())
    if len(folds) < 2:
        return apply(t, tune(t))
    return pd.concat([apply(t[t.fold == k], tune(t[t.fold != k])) for k in folds])


def tune_murmur(t: pd.DataFrame) -> dict:
    y = t.patient_murmur.to_numpy()
    best = max((weighted_accuracy(y, murmur_decision(t, a, b)), a, b) for a in GRID[::3] for b in GRID[::3])
    return {"present": float(best[1]), "unknown": float(best[2])}


def murmur_decision(t: pd.DataFrame, present: float, unknown: float) -> np.ndarray:
    pred = np.full(len(t), ABSENT)
    pred[(t.p_unknown >= unknown).to_numpy()] = UNKNOWN
    pred[(t.p_present >= present).to_numpy()] = PRESENT
    return pred


# ---- reports --------------------------------------------------------------------------------------------------------

def report(t: pd.DataFrame) -> dict:
    y, pos, zone = t.pathology.to_numpy() == 1, t.positive.to_numpy(dtype=bool), t.zone.to_numpy()
    clear = zone != 2
    return {"auroc": auroc(y, t.score.to_numpy()), "auprc": float(average_precision_score(y, t.score)) if y.any() else float("nan"),
            "sensitivity": rate(pos[y]), "specificity": rate(~pos[~y]), "brier": rate((t.score.to_numpy() - y) ** 2),
            "unclear": rate(~clear), "sensitivity_when_clear": rate(zone[y & clear] == 1), "specificity_when_clear": rate(zone[~y & clear] == 0)}


def type_report(t: pd.DataFrame) -> dict:
    """Which defect, among ill children with a known defect. chance - always naming the most frequent one."""
    y, p = t.type.to_numpy(), t[[f"p_{k}" for k in TYPES]].to_numpy()
    out = {"top1": rate(p.argmax(1) == y), "chance": float(np.bincount(y, minlength=len(TYPES)).max() / len(y))}
    return out | {f"auroc_{k}": auroc(y == j, p[:, j]) for j, k in enumerate(TYPES)}


def selection_score(t: pd.DataFrame) -> float:
    """Model choice: ZCHSound diagnosis and CirCor audible disease, equally."""
    z, c = t[t.dataset == "zchsound"], t[(t.dataset == "circor") & (t.weight > 0)]
    parts = [auroc(d.pathology.to_numpy(), d.score.to_numpy()) for d in (z, c) if len(d)]
    return float(np.mean(parts))


def murmur_report(t: pd.DataFrame, thr: dict) -> dict:
    y = t.patient_murmur.to_numpy()
    known = y != UNKNOWN
    return {"wacc": weighted_accuracy(y, murmur_decision(t, **thr)), "auroc": auroc(y[known] == PRESENT, t.p_present.to_numpy()[known])}


def subgroups(t: pd.DataFrame) -> dict:
    """Where the score comes from - and where it does not."""
    out = {}

    def add(name, d):
        if d.pathology.nunique() == 2:
            out[name] = {"ill": int((d.pathology == 1).sum()), "healthy": int((d.pathology == 0).sum()),
                         "auroc": auroc(d.pathology.to_numpy(), d.score.to_numpy())}

    c = t[t.dataset == "circor"]
    add("circor: murmur absent (silent disease)", c[c.patient_murmur == ABSENT])
    add("circor: ill with audible murmur vs healthy", c[(c.pathology == 0) | (c.patient_murmur == PRESENT)])
    add("circor: innocent vs pathological murmur", c[c.patient_murmur == PRESENT])
    z = t[t.dataset == "zchsound"]
    for d in TYPES:
        add(f"zchsound: {d} vs healthy", z[z.diagnosis.isin(["NORMAL", d])])
    for s, d in z.groupby("stratum"):
        add(f"zchsound: age {s[4:]}", d)
    return out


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slice: the metric is undefined here
        return {k: {"value": point[k], "ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]} for k, v in acc.items()}

