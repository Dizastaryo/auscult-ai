"""Calibrate and tune on out-of-fold predictions. `--final` additionally opens the locked test and external sets (do it once)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from . import metrics
from .config import CV_FOLDS, PRESENT, UNKNOWN
from .model import CardioNet
from .train import ID_COLUMNS, load_signals, predict

LOGITS = ["logit_0", "logit_1", "logit_2"]


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_temperature(rec: pd.DataFrame) -> float:
    z, y = rec[LOGITS].to_numpy(), rec.murmur.to_numpy()

    def nll(t):
        return -np.log(softmax(z / t)[np.arange(len(y)), y] + 1e-12).mean()

    return float(minimize_scalar(nll, bounds=(0.3, 5), method="bounded").x)


def add_probs(win: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """Window logits -> recording probabilities (mean over windows), the same order of operations as the exported model."""
    p = softmax(win[LOGITS].to_numpy() / temperature)
    win = win.assign(p_present=p[:, PRESENT], p_unknown=p[:, UNKNOWN], p_abnormal=1 / (1 + np.exp(-win.logit_abnormal)))
    how = {c: "first" for c in ID_COLUMNS if c != "rec_id"} | {c: "mean" for c in ("p_present", "p_unknown", "p_abnormal")}
    return win.groupby("rec_id", sort=False).agg(how).reset_index()


def load_models(run: Path, device) -> list[CardioNet]:
    out = []
    for k in range(CV_FOLDS):
        d = run / f"fold{k}"
        m = CardioNet(json.loads((d / "done.json").read_text())["width"])
        m.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        out.append(m.to(device).eval())
    return out


def ensemble_probs(models, df, signals, device, temperature: float) -> pd.DataFrame:
    parts = [add_probs(predict(m, df, signals, device), temperature) for m in models]
    out = parts[0].copy()
    for c in ("p_present", "p_unknown", "p_abnormal"):
        out[c] = np.mean([p[c] for p in parts], axis=0)
    return out


def external_report(t: pd.DataFrame) -> dict:
    y = t.abnormal.to_numpy()
    return {"auroc_abnormal_head": metrics.auroc(y, t.p_abnormal.to_numpy()), "auroc_murmur_head": metrics.auroc(y, t.p_present.to_numpy())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--run", type=Path, default=Path("runs/base"))
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    oof = pd.concat([pd.read_csv(a.run / f"fold{k}" / "oof.csv", keep_default_na=False) for k in range(CV_FOLDS)], ignore_index=True)
    temperature = fit_temperature(oof)
    t = metrics.patient_table(add_probs(oof, temperature))
    thr = metrics.tune_thresholds(t)
    # Note: thresholds are tuned on these same OOF scores, so OOF wacc is slightly optimistic; the locked test is the reported number.
    res = {"temperature": temperature, "thresholds": thr, "oof": metrics.bootstrap(t, lambda d: metrics.report(d, thr))}
    if a.final:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = load_models(a.run, device)
        df = pd.read_csv(a.root / "manifest.csv", dtype={"fold": str}, keep_default_na=False)
        sets = [("test", df[df.fold == "test"])]
        sets += [(f"external/{n}", d) for n, d in df[df.fold == "external"].groupby("dataset")]
        for name, sub in sets:
            rec = ensemble_probs(models, sub, load_signals(sub, a.root), device, temperature)
            rec.to_csv(a.run / f"pred_{name.replace('/', '_')}.csv", index=False)
            fn = (lambda d: metrics.report(d, thr)) if name == "test" else external_report
            res[name] = metrics.bootstrap(metrics.patient_table(rec), fn)
            if name != "test":
                for src, d in rec.groupby("source"):
                    res[f"{name}/{src}"] = external_report(metrics.patient_table(d))
    (a.run / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
