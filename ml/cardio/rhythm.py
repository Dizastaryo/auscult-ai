"""Pulse and rhythm from the heart sound; truth from the ECG that was recorded together with it (HFrEF).

No neural network: a regular heart makes the loudness envelope repeat itself, an irregular one does not. Explainable and testable.
  python -m cardio.rhythm --root data --out runs/rhythm
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import IGNORE, SAMPLE_RATE

QRS = butter(3, [8, 20], "bandpass", fs=500, output="sos")
FEATURES = ["best", "second", "typical", "salience"]
# Two limits on people with a regular rhythm: above the first the answer is "unclear, repeat", above the second "irregular rhythm".
# Noisy recordings land in between: removing them by beat salience was tried and did not help (docs/data_analysis.md).
SPECIFICITY_UNCLEAR, SPECIFICITY_SURE = 0.95, 0.99
PULSE_STRENGTH = 0.4        # a pulse is shown only if the sound repeats itself this well and the rhythm raises no alarm


# ---- truth from the ECG

def ecg_beats(ecg: np.ndarray, sr: int) -> np.ndarray:
    """R peak times in seconds."""
    y = np.abs(sosfiltfilt(QRS if sr == 500 else butter(3, [8, 20], "bandpass", fs=sr, output="sos"), ecg))
    w = int(0.08 * sr)
    y = np.convolve(y, np.ones(w) / w, "same")
    height = 0.45 * np.median([y[i:i + sr].max() for i in range(0, max(1, len(y) - sr), sr)])
    return find_peaks(y, height=height, distance=int(0.28 * sr))[0] / sr


def ecg_rhythm(ecg: np.ndarray, sr: int) -> tuple[float, float]:
    """(heart rate, share of beat-to-beat changes above 12%); NaN when fewer than 12 intervals were found."""
    rr = np.diff(ecg_beats(ecg, sr))
    if len(rr) < 12:
        return np.nan, np.nan
    return 60 / float(np.median(rr)), float(np.mean(np.abs(np.diff(rr)) / rr.mean() > 0.12))


def irregular_label(shares: np.ndarray) -> int:
    """1: irregular in all recordings of a person; 0: regular; IGNORE: occasional extra beats or unreadable."""
    s = np.asarray(shares, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < 3:
        return IGNORE
    if np.median(s) >= 0.3 and s.min() >= 0.18:
        return 1
    return 0 if np.median(s) < 0.05 else IGNORE


# ---- the same from sound

def sound_rhythm(x: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """bpm, strength of repetition 0..1, salience (how far the beats stand out of the background)."""
    step = sr // 100
    e = np.abs(x[:len(x) // step * step]).reshape(-1, step).mean(1)
    if len(e) < 300 or e.max() <= 0:
        return {"bpm": np.nan, "strength": 0.0, "salience": 0.0}
    salience = float(np.quantile(e, 0.95) / (np.median(e) + 1e-12))
    e = np.convolve(np.minimum(e, np.quantile(e, 0.98)), np.ones(5) / 5, "same")
    e = e - e.mean()
    n = len(e)
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, 2 * n)) ** 2)[:160] / np.arange(n, n - 160, -1)
    if ac[0] <= 0:
        return {"bpm": np.nan, "strength": 0.0, "salience": 0.0}
    ac = ac / ac[0]
    k = 27 + int(np.argmax(ac[27:151]))
    return {"bpm": 6000 / k, "strength": float(np.clip(ac[k], 0, 1)), "salience": salience}


def person_features(rec: pd.DataFrame) -> pd.DataFrame:
    """Noise spoils single recordings, arrhythmia all of them: the best point of a person tells them apart."""
    def one(d):
        d = d.sort_values("strength", ascending=False)
        s = d.strength.to_numpy()
        return pd.Series({"best": s[0], "second": s[1] if len(s) > 1 else s[0], "typical": float(np.median(s)),
                          "salience": float(np.log(np.median(d.salience) + 1e-6)), "bpm": d.bpm.iloc[0]})

    return rec.groupby("patient")[["strength", "salience", "bpm"]].apply(one)


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))


def limits(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(p[y == 0], SPECIFICITY_UNCLEAR)), float(np.quantile(p[y == 0], SPECIFICITY_SURE))


def ci(y, p, n=1000, seed=0):
    rng, v = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def evaluate(t: pd.DataFrame) -> dict:
    """t: person table with features, irregular, irr_share, hr_ecg, fold. Official folds: nobody influences the model that judges them."""
    t = t.copy()
    t["p"], t["alarm"], t["sure"] = np.nan, False, False
    main = t.fold != "community"
    fit = main & (t.irregular != IGNORE)
    for k in sorted(t.fold.unique()):
        tr = fit & (t.fold != k)
        m = make_model().fit(t.loc[tr, FEATURES], t.irregular[tr])
        lo, hi = limits(m.predict_proba(t.loc[tr, FEATURES])[:, 1], t.irregular[tr].to_numpy())
        te = t.fold == k
        t.loc[te, "p"] = m.predict_proba(t.loc[te, FEATURES])[:, 1]
        t.loc[te, "alarm"], t.loc[te, "sure"] = t.p[te] >= lo, t.p[te] >= hi
    res = {}
    for name, part in (("main_hospital", main), ("community", ~main)):
        d = t[part]
        clear = d[d.irregular != IGNORE]
        y, p = (clear.irregular == 1).to_numpy(), clear.p.to_numpy()
        res[name] = {"people": len(d), "irregular": int(y.sum()), "regular": int((~y).sum()), "occasional_extra_beats": int((d.irregular == IGNORE).sum())}
        if 0 < y.sum() < len(y):
            everyone = (d.irregular == 1).to_numpy()
            res[name] |= {"auroc_clear_cases": float(roc_auc_score(y, p)), "ci95": ci(y, p), "auroc_everyone": float(roc_auc_score(everyone, d.p)),
                          "irregular_people": {"told_irregular": float(clear.sure[y].mean()), "told_unclear": float((clear.alarm & ~clear.sure)[y].mean()),
                                               "missed": float((~clear.alarm[y]).mean())},
                          "regular_people": {"told_irregular": float(clear.sure[~y].mean()), "told_unclear": float((clear.alarm & ~clear.sure)[~y].mean()),
                                             "told_regular": float((~clear.alarm[~y]).mean())}}
            extra = d[d.irregular == IGNORE]
            if len(extra):
                res[name]["people_with_occasional_extra_beats"] = {"told_irregular": float(extra.sure.mean()), "told_unclear": float((extra.alarm & ~extra.sure).mean())}
        err = (d.bpm - d.hr_ecg).abs()
        sure = (d.best >= PULSE_STRENGTH) & ~d.alarm.astype(bool) & d.hr_ecg.notna()
        res[name]["pulse"] = {"answered": float(sure.mean()), "within_5_bpm": float((err[sure] <= 5).mean()), "median_error": float(err[sure].median())}
    return {"results": res, "people": t}


def main() -> None:
    from .adult import read
    from .train import load_signals
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = read(a.root)
    rows = []
    for r in df.itertuples():       # one recording at a time: nothing has to stay in memory
        x = load_signals(df.loc[[r.Index]], a.root)[r.rec_id]
        rows.append({"patient": r.patient, **sound_rhythm(x)})
    people = df.groupby("patient").agg(fold=("fold", "first"), irregular=("irregular", "first"), irr_share=("irr_share", "first"),
                                       hr_ecg=("hr_ecg", "first"), low=("low", "first"))
    out = evaluate(people.join(person_features(pd.DataFrame(rows))))
    a.out.mkdir(parents=True, exist_ok=True)
    out["people"].to_csv(a.out / "rhythm_people.csv")
    (a.out / "rhythm.json").write_text(json.dumps(out["results"], indent=1))
    t = out["people"]
    fit = t[(t.fold != "community") & (t.irregular != IGNORE)]
    m = make_model().fit(fit[FEATURES], fit.irregular)
    sc, lr = m[0], m[1]
    (a.out / "rhythm_model.json").write_text(json.dumps({      # plain numbers: the server needs no pickle
        "features": FEATURES, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
        **dict(zip(("unclear_from", "irregular_from"), limits(m.predict_proba(fit[FEATURES])[:, 1], fit.irregular.to_numpy()))),
        "pulse_strength": PULSE_STRENGTH}, indent=1))
    print(json.dumps(out["results"], indent=1))


if __name__ == "__main__":
    main()
