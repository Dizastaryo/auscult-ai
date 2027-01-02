"""The rule of ml/docs/server_network.md, applied by a program written before the results came (2027-01-01): does the middle network replace
the served one? All 1127 development children whose disease can be heard or who are healthy, out of fold; thresholds always come from the
other folds' clean recordings on their own stethoscope. The locked test takes no part.

python -m cardio.mid_verdict --new ../runs/mid --seconds 5.1 9.0 --out ../runs/mid/verdict.json"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import conformal as cf

ALPHA = 0.05
SNRS = ("10dB", "5dB", "0dB")
FOREIGN_BEFORE = {"missed_ill": 0.070, "false_alarm": 0.100}            # the served network, ml/docs/device.md


def read(files: list[Path]) -> pd.DataFrame:
    """Predictions per child; the ill without a murmur left out, as in every such table: there is nothing to hear."""
    t = pd.concat([pd.read_csv(f, dtype={"fold": str}, keep_default_na=False) for f in files], ignore_index=True)
    silent = (t.dataset == "circor") & (t.pathology == 1) & (t.patient_murmur != 1)
    return t[~silent].assign(y=lambda v: v.pathology.astype(int), score=lambda v: v.logit)


def said(t: pd.DataFrame, clean: pd.DataFrame) -> np.ndarray:
    a = np.full(len(t), -2)
    for k in t.fold.unique():
        cal, held = clean[clean.fold != k], (t.fold == k).to_numpy()
        a[held] = cf.answer(t.score.to_numpy()[held], cf.thresholds(cal.score.to_numpy(), cal.y.to_numpy(), ALPHA))
    return a


def verdict(new_noise: pd.DataFrame, new_device: pd.DataFrame, old_noise: pd.DataFrame, seconds: tuple[float, float] | None = None, n: int = 2000) -> dict:
    """noise tables: column `noise` (clean, 10dB, 5dB, 0dB); the device table: column `device` (own, foreign), as it is (not equalized)."""
    new = {k: g.sort_values("patient").reset_index(drop=True) for k, g in new_noise.groupby("noise")}
    old = {k: g.sort_values("patient").reset_index(drop=True) for k, g in old_noise.groupby("noise")}
    device = {k: g.sort_values("patient").reset_index(drop=True) for k, g in new_device[~new_device.equalized.astype(str).eq("True")].groupby("device")}
    people = list(old["clean"].patient)
    for name, t in {**new, **{f"{k} stethoscope": v for k, v in device.items()}}.items():
        assert list(t.patient) == people, f"{name}: other children than the served network answered ({len(t)} against {len(people)})"
    auc = lambda t: {d: float(roc_auc_score(g.y, g.score)) for d, g in t.groupby("dataset")}
    a_new, a_old = said(new["clean"], new["clean"]), said(old["clean"], old["clean"])
    rng, rows = np.random.default_rng(0), list(old["clean"].groupby("group").indices.values())
    gain = (a_new == -1).astype(float) - (a_old == -1).astype(float)          # linked records of one child are drawn together
    size, total = np.array([len(r) for r in rows]), np.array([gain[r].sum() for r in rows])
    draws = [total[i].sum() / size[i].sum() for i in (rng.integers(0, len(rows), len(rows)) for _ in range(n))]
    judged = {k: cf.judge(new[k].score.to_numpy(), new[k].y.to_numpy(), said(new[k], new["clean"])) for k in ("clean", *SNRS)}
    judged["foreign stethoscope"] = cf.judge(device["foreign"].score.to_numpy(), device["foreign"].y.to_numpy(), said(device["foreign"], device["own"]))
    now, was, far = auc(new["clean"]), auc(old["clean"]), judged["foreign stethoscope"]
    ci = np.percentile(draws, [2.5, 97.5]).tolist()
    checks = {"1 AUROC not lower by more than 0.01 on each set": all(now[d] >= was[d] - 0.01 for d in was),
              "2 unclear less often, CI below zero": ci[1] < 0,
              "3 under held-out noise missed and false at most 5%": all(max(judged[s]["missed_ill"], judged[s]["false_alarm"]) <= ALPHA for s in SNRS),
              "4 at most twice the time": None if seconds is None else seconds[1] <= 2 * seconds[0],
              "5 foreign stethoscope: better than the served network on both": all(far[k] < v for k, v in FOREIGN_BEFORE.items())}
    return {"children": len(people), "auroc": {"new": now, "served": was}, "unclear": {"new": judged["clean"]["unclear"], "served": float((a_old == -1).mean()),
            "difference": float(gain.mean()), "ci95": ci}, "answers": {k: {m: v[m] for m in ("missed_ill", "false_alarm", "unclear")} for k, v in judged.items()},
            "checks": checks, "replaces": None if None in checks.values() and all(v is not False for v in checks.values()) else all(checks.values())}


SPREAD = (3.0, 2.6)                 # of the two networks' logits on clean recordings of folds 0-2
FRESH = ("3", "4")                  # the folds nobody had seen when the pair was chosen


def together(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The pair's score from the served network's logit and the middle one's; chosen on folds 0-2 (ml/docs/server_network.md)."""
    return (a / SPREAD[0] + 2 * b / SPREAD[1]) / 3


def pair_verdict(new_noise: pd.DataFrame, new_device: pd.DataFrame, old_noise: pd.DataFrame, old_device: pd.DataFrame,
                 seconds: tuple[float, float] | None = None, n: int = 2000) -> dict:
    """The second rule: both networks listen. Judged on the fresh folds; only the 5% bound under noise is asked of all children."""
    plain = lambda t: t[~t.equalized.astype(str).eq("True")]
    table = lambda noise, device: pd.concat([noise.assign(cond=noise.noise), plain(device).assign(cond=plain(device).device)])
    t = table(old_noise, old_device).merge(table(new_noise, new_device)[["patient", "cond", "score"]], on=["patient", "cond"], suffixes=("", "_new"), validate="1:1")
    assert len(t) == len(table(old_noise, old_device)), "the two networks answered different children"
    t["pair"] = together(t.score.to_numpy(), t.score_new.to_numpy())
    ref = {"foreign": "own"}
    got = {}
    for who, col in (("served", "score"), ("pair", "pair")):
        u = t.assign(score=t[col])
        by = {c: g.sort_values("patient").reset_index(drop=True) for c, g in u.groupby("cond")}
        got[who] = {c: g.assign(said=said(g, by[ref.get(c, c if c == "own" else "clean")])) for c, g in by.items()}
    fresh = {w: {c: g[g.fold.isin(FRESH)].reset_index(drop=True) for c, g in v.items()} for w, v in got.items()}
    judge = lambda g: {k: v for k, v in cf.judge(g.score.to_numpy(), g.y.to_numpy(), g.said.to_numpy()).items() if k in ("missed_ill", "false_alarm", "unclear")}
    now = {w: {c: judge(g) for c, g in v.items()} for w, v in fresh.items()}
    whole = {c: judge(g) for c, g in got["pair"].items()}
    auc = {w: {d: float(roc_auc_score(g.y, g.score)) for d, g in v["clean"].groupby("dataset")} for w, v in fresh.items()}
    gain = np.mean([(fresh["pair"][s].said == -1).astype(float) - (fresh["served"][s].said == -1).astype(float) for s in SNRS], axis=0)
    rows = list(fresh["served"]["clean"].groupby("group").indices.values())
    size, total, rng = np.array([len(r) for r in rows]), np.array([gain[r].sum() for r in rows]), np.random.default_rng(0)
    ci = np.percentile([total[i].sum() / size[i].sum() for i in (rng.integers(0, len(rows), len(rows)) for _ in range(n))], [2.5, 97.5]).tolist()
    p, s = now["pair"], now["served"]
    checks = {"1 fresh: AUROC not lower by more than 0.01": all(auc["pair"][d] >= v - 0.01 for d, v in auc["served"].items()),
              "2 fresh: unclear on clean recordings at most 2 points more": p["clean"]["unclear"] <= s["clean"]["unclear"] + 0.02,
              "3 fresh: unclear under noise less often, CI below zero": ci[1] < 0,
              "4 fresh: foreign stethoscope not worse on both": all(p["foreign"][k] <= s["foreign"][k] for k in ("missed_ill", "false_alarm")),
              "5 all: under noise missed and false at most 5%": all(max(whole[c]["missed_ill"], whole[c]["false_alarm"]) <= ALPHA for c in SNRS),
              "6 at most twice the time": None if seconds is None else seconds[1] <= 2 * seconds[0]}
    return {"fresh_children": int(len(gain)), "auroc_fresh": auc, "fresh": now, "pair_all": whole, "unclear_under_noise_change": {"value": float(gain.mean()), "ci95": ci},
            "checks": {k: None if v is None else bool(v) for k, v in checks.items()},
            "pair_goes_to_the_server": None if None in checks.values() and all(v is not False for v in checks.values()) else bool(all(checks.values()))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--new", type=Path, required=True, help="the unpacked results: noise*/noise_predictions.csv, device/device_fold*.csv")
    p.add_argument("--old", type=Path, default=Path("../runs/robust/noise/noise_predictions.csv"))
    p.add_argument("--old-run", default="robust")
    p.add_argument("--seconds", type=float, nargs=2, help="the analysis of four recordings on the laptop: served, new")
    p.add_argument("--old-device", type=Path, default=Path("../runs/device"))
    p.add_argument("--pair-seconds", type=float, nargs=2, help="the same with both networks: served, pair")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    old = read([a.old])
    old = old[old.run == a.old_run]
    noise, device = read(sorted(a.new.rglob("noise_predictions.csv"))), read(sorted(a.new.rglob("device_fold*.csv")))
    r = {"middle": verdict(noise, device, old, a.seconds),
         "pair": pair_verdict(noise, device, old, read(sorted(a.old_device.rglob("device_fold*.csv"))), a.pair_seconds)}
    print(json.dumps(r, indent=1))
    if a.out:
        a.out.write_text(json.dumps(r, indent=1))
