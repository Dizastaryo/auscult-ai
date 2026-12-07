"""Evaluation and comparison of adult runs: python -m cardio.adult_eval --root data --runs runs/cnn runs/m2d [--community]

The answer "pump function reduced" is a logistic combination of the EF<=40% logit and the predicted EF. For every fold it and its threshold are
fitted on the other folds only. Reference points: sound-only network of the dataset's authors 0.875 on the same folds; pulse alone about 0.67.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from .adult import read
from .adult_train import predict
from .evaluate import finished_folds
from .metrics import auroc, bootstrap, rate
from .model import AdultNet
from .train import load_signals

RAW = ["logit_40", "ef_pred"]
X = ["z_logit", "z_ef"]
GRID = np.linspace(0.02, 0.98, 97)


def oof(run: Path) -> pd.DataFrame:
    t = pd.concat([pd.read_csv(d / "oof.csv", dtype={"fold": str, "patient": str}) for d in finished_folds(run)], ignore_index=True).set_index("patient")
    return align(t, scales(t))


def scales(t: pd.DataFrame) -> dict[str, dict]:
    """Networks of different folds answer on different scales. Each one's mean and spread over the people it has not seen, diagnoses unused."""
    return {k: {c: [float(d[c].mean()), float(d[c].std() + 1e-9)] for c in RAW} for k, d in t.groupby("fold")}


def align(t: pd.DataFrame, sc: dict[str, dict]) -> pd.DataFrame:
    """Bring the answers of every network to one scale."""
    out = t.copy()
    for z, c in zip(X, RAW):
        out[z] = [(v - sc[k][c][0]) / sc[k][c][1] for v, k in zip(t[c], t.fold)]
    return out


def fit_head(t: pd.DataFrame) -> dict:
    """Combination, main threshold (balanced accuracy) and the two thresholds around the "unclear" zone."""
    mu, sd = t[X].mean(), t[X].std() + 1e-9
    m = LogisticRegression(C=1.0, class_weight="balanced").fit(((t[X] - mu) / sd).to_numpy(), t.low)
    h = {"mean": mu.tolist(), "scale": sd.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0])}
    s, y = score(t, h), t.low.to_numpy() == 1
    sens, spec = np.array([(s[y] >= c).mean() for c in GRID]), np.array([(s[~y] < c).mean() for c in GRID])
    h |= {"main": float(GRID[int(np.argmax(sens + spec))]), "low": float(GRID[sens >= 0.9].max()) if (sens >= 0.9).any() else float(GRID[0]),
          "high": float(GRID[spec >= 0.9].min()) if (spec >= 0.9).any() else float(GRID[-1])}
    if h["low"] > h["high"]:
        h["low"] = h["high"] = h["main"]
    return h


def score(t: pd.DataFrame, h: dict) -> np.ndarray:
    z = (t[X].to_numpy() - np.array(h["mean"])) / np.array(h["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(h["coef"]) + h["intercept"])))


def apply(t: pd.DataFrame, h: dict) -> pd.DataFrame:
    s = score(t, h)
    return t.assign(score=s, positive=s >= h["main"], zone=np.select([s < h["low"], s >= h["high"]], [0, 1], 2))


def crossfit(t: pd.DataFrame) -> pd.DataFrame:
    folds = sorted(t.fold.unique())
    if len(folds) < 2:
        return apply(t, fit_head(t))
    return pd.concat([apply(t[t.fold == k], fit_head(t[t.fold != k])) for k in folds])


def report(t: pd.DataFrame) -> dict:
    y, pos, zone = t.low.to_numpy() == 1, t.positive.to_numpy(dtype=bool), t.zone.to_numpy()
    clear = zone != 2
    out = {"auroc": auroc(y, t.score.to_numpy()), "sensitivity": rate(pos[y]), "specificity": rate(~pos[~y]), "unclear": rate(~clear),
           "sensitivity_when_clear": rate(zone[y & clear] == 1), "specificity_when_clear": rate(zone[~y & clear] == 0)}
    if len(t) > 2:
        out |= {"ef_spearman": float(spearmanr(t.ef_pred, t.ef)[0]), "ef_mean_abs_error": float((t.ef_pred - t.ef).abs().mean())}
    return out


def subgroups(t: pd.DataFrame) -> dict:
    """Is it the heart muscle or the pulse, the rhythm, the enrolment source?"""
    parts = {"pulse 60-90 only": t.hr_ecg.between(60, 90), "regular rhythm only": t.irregular == 0, "main ID type only": t.main_id == 1,
             "low EF vs clearly normal (>= 55%)": (t.low == 1) | (t.ef >= 0.55), "low EF vs borderline (41-54%)": t.ef < 0.55}
    out = {n: {"low": int(t.low[m].sum()), "others": int((t.low[m] == 0).sum()), "auroc": auroc(t.low[m].to_numpy(), t.score[m].to_numpy())}
           for n, m in parts.items()}
    out["pulse alone (reference)"] = {"low": int(t.low.sum()), "others": int((t.low == 0).sum()), "auroc": auroc(t.low.to_numpy(), t.hr_ecg.to_numpy())}
    not_low = t[t.low == 0]
    out["score against EF among people without low EF (spearman)"] = float(spearmanr(not_low.score, not_low.ef)[0])
    return out


def with_group(t: pd.DataFrame) -> pd.DataFrame:
    return t.assign(group=t.index)


def community(run: Path, root: Path, h: dict) -> dict:
    df = read(root)
    df = df[df.fold == "community"].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    signals, parts, sc = load_signals(df, root), [], scales(oof(run))
    for d in finished_folds(run):
        m = AdultNet(json.loads((d / "done.json").read_text())["backbone"])
        m.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        one = predict(m.to(device), df, signals, device).set_index("patient")
        parts.append(align(one.assign(fold=d.name.removeprefix("fold")), sc))       # with the scale of this very network
    t = parts[0].copy()
    for c in X + RAW:
        t[c] = np.mean([p[c] for p in parts], axis=0)
    t = apply(t, h)
    t.to_csv(run / "community.csv")
    ok = t[t.low == 0]
    return {"people_without_low_ef": len(ok), "false_alarms": rate(ok.positive), "sure_alarms": rate(ok.zone == 1), "unclear": rate(ok.zone == 2),
            "low_ef_found": f"{int(t.positive[t.low == 1].sum())} of {int(t.low.sum())} (same hospital as training, not evidence of transfer)"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--community", action="store_true", help="also count false alarms in the second hospital (best run only)")
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    tables, res = {}, {}
    for run in a.runs:
        t = oof(run)
        s = with_group(crossfit(t))
        res[run] = {"backbone": json.loads((finished_folds(run)[0] / "done.json").read_text())["backbone"], "folds": len(finished_folds(run)),
                    "head": fit_head(t), "scales": scales(t), "auroc_by_fold": {k: auroc(d.low.to_numpy(), d.score.to_numpy()) for k, d in s.groupby("fold")},
                    "oof": bootstrap(s, report, a.bootstrap), "subgroups": subgroups(s)}
        tables[run] = t
        s.to_csv(run / "oof_scored.csv")
    best = max(a.runs, key=lambda r: res[r]["oof"]["auroc"]["value"])
    print("| run | mean AUROC of the folds | AUROC | sensitivity | specificity | unclear | EF spearman | EF error |\n|---|---|---|---|---|---|---|---|")
    for run, r in res.items():
        o = r["oof"]
        v = list(r["auroc_by_fold"].values())
        print(f"| {run.name} | {np.mean(v):.3f} +- {np.std(v):.3f} | " + " | ".join(f"{o[k]['value']:.3f} [{o[k]['ci95'][0]:.3f}; {o[k]['ci95'][1]:.3f}]" for k in
                                               ("auroc", "sensitivity", "specificity", "unclear", "ef_spearman", "ef_mean_abs_error")) + " |")
    if len(a.runs) > 1:
        print("\nensembles (out-of-fold AUROC; chosen on the same people, so slightly optimistic):")
        blends = []
        for n in range(1, len(a.runs) + 1):
            for combo in itertools.combinations(a.runs, n):
                t = tables[combo[0]].copy()
                for c in X + RAW:
                    t[c] = np.mean([tables[r].loc[t.index, c] for r in combo], axis=0)
                s = crossfit(t)
                blends.append((auroc(s.low.to_numpy(), s.score.to_numpy()), " + ".join(r.name for r in combo)))
        for v, n in sorted(blends, reverse=True):
            print(f"  {v:.4f}  {n}")
    print(f"\nbest single: {best.name}\nsubgroups:", json.dumps(res[best]["subgroups"], indent=1))
    if a.community:
        res[best]["community"] = community(best, a.root, res[best]["head"])
        print("second hospital:", json.dumps(res[best]["community"], indent=1))
    for run, r in res.items():
        (run / "metrics.json").write_text(json.dumps(r, indent=1))
    (best.parent / "best.txt").write_text(best.name)


if __name__ == "__main__":
    main()
