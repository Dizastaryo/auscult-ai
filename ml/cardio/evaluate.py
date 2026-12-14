"""Evaluation of one run.

default      out-of-fold metrics with cross-fitted calibration and thresholds
--transfer   datasets hidden with `train --exclude`: how the model behaves on a hospital it has never seen
--final      the locked CirCor and ZCHSound people (once, for the finally chosen model)
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from . import metrics
from .config import IGNORE
from .model import HeartNet
from .train import load_signals, predict, read_manifest


def finished_folds(run: Path) -> list[Path]:
    folds = sorted(d for d in run.glob("fold*") if (d / "done.json").exists())
    if not folds:
        raise FileNotFoundError(f"no finished folds in {run}")
    return folds


def load_models(run: Path, device) -> list[HeartNet]:
    out = []
    for d in finished_folds(run):
        m = HeartNet(json.loads((d / "done.json").read_text())["backbone"])
        m.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        out.append(m.to(device).eval())
    return out


def oof_table(run: Path) -> pd.DataFrame:
    """Every fold's recordings were predicted by the one model that has not seen these people."""
    parts = [pd.read_csv(d / "oof.csv", keep_default_na=False, dtype={"fold": str}) for d in finished_folds(run) if (d / "oof.csv").exists()]
    return pd.concat([metrics.patient_table(p) for p in parts])


def describe(t: pd.DataFrame, murmur_thr: dict | None, n: int) -> dict:
    """Separately per dataset: pooled scores would hide device shortcuts."""
    res = {"subgroups": metrics.subgroups(t), "datasets": {}}
    for name, d in t.groupby("dataset"):
        r = {"patients": len(d), "ill": int((d.pathology == 1).sum()), **metrics.bootstrap(d, metrics.report, n)}
        m = d[d.patient_murmur != IGNORE]
        if len(m) and murmur_thr:
            r["murmur_sign"] = metrics.bootstrap(m, lambda q: metrics.murmur_report(q, murmur_thr), n)
        k = d[d.type != IGNORE]
        if len(k):
            r["defect_type"] = metrics.bootstrap(k, metrics.type_report, n)
        res["datasets"][name] = r
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--final", action="store_true")
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    t = oof_table(a.run)
    cal = metrics.tune(t)
    m = t[t.patient_murmur != IGNORE]
    murmur_thr = metrics.tune_murmur(m) if len(m) else None
    scored = metrics.crossfit(t)
    res = {"backbone": json.loads((finished_folds(a.run)[0] / "done.json").read_text())["backbone"], "folds": len(finished_folds(a.run)),
           "calibration": cal, "murmur_thresholds": murmur_thr, "selection": metrics.selection_score(scored),
           "oof": describe(scored, murmur_thr, a.bootstrap)}
    df, jobs = read_manifest(a.root), []
    if a.transfer:
        # the hidden hospital's development part only: the locked-test children stay locked even from a model that never saw their hospital
        hidden = json.loads((a.run / "args.json").read_text())["exclude"]
        jobs.append(("transfer", df[df.dataset.isin(hidden) & (df.fold != "test")]))
    if a.final:
        jobs.append(("test", df[df.fold == "test"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, sub in jobs:
        if not len(sub):
            raise SystemExit(f"nothing to evaluate for {name}: train with --exclude first")
        sub = sub.reset_index(drop=True)
        signals = load_signals(sub, a.root)
        tables = []
        for x in load_models(a.run, "cpu"):     # one at a time: five transformers do not have to fit together
            tables.append(metrics.patient_table(predict(x.to(device), sub, signals, device)))
            x.to("cpu")
        out = metrics.ensemble_table(tables)
        out = metrics.apply(out, cal)
        out.to_csv(a.run / f"pred_{name}.csv")
        res[name] = describe(out, murmur_thr, a.bootstrap)
    (a.run / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
