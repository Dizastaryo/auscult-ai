"""Linear evaluation of frozen encoders: the standard test of a self-supervised representation (M2D's authors use it too). A frozen network
gives features, a regularised logistic regression on top answers, on the same people-level folds as every model of this project.

Only the encoder differs: the same three views standardised the same way (cardio.foundation.Views), the same features (mean + max over
time of the per-time-step features, M2D's own recipe), the same classifier with its strength chosen by an inner cross-validation.

Tasks, all by people and out of fold:
  circor_murmur   CirCor: murmur present vs absent (the George B. Moody 2022 question)
  circor_outcome  CirCor: abnormal outcome among children whose disease can be heard (the product question)
  zch_defect      ZCHSound: defect vs healthy
  zch_type        ZCHSound: VSD / ASD / PDA (macro AUROC)
  circor_to_zch, zch_to_circor   trained on one hospital, tested on the other
  hfref_low_ef    HFrEF adults: ejection fraction <= 40%, the authors' folds
Noise: circor_murmur, circor_outcome and zch_defect again, with household sounds and speech the pre-training never used (ESC-50 fold 5,
FSDD speakers george and lucas) mixed into the held-out recordings at 10, 5 and 0 dB; the classifier is trained on clean recordings.
Statistics: AUROC with a 95% bootstrap interval over people; every pair of encoders by a paired bootstrap of the difference.

  python -m cardio.probe --root data --work data/foundation --out runs/foundation/probe \
      --encoders as220930=data/m2d as221006=runs/foundation/audioset heart=runs/foundation/heart
"""
import argparse
import hashlib
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import dsp
from .foundation import Views, to_frames, unit
from .model import M2D

SNRS = (10, 5, 0)
NOISY_TASKS = ("circor_murmur", "circor_outcome", "zch_defect")
STRENGTHS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def weights_file(path: Path) -> Path:
    found = [path] if path.is_file() else sorted(path.rglob("*.pth"))
    if not found:
        raise FileNotFoundError(f"no checkpoint under {path}")
    return found[0]


@torch.no_grad()
def features(net: M2D, views: Views, signals: list[np.ndarray], device, batch: int = 128) -> np.ndarray:
    """Per recording: every 5 s window -> per-time-step features [31, 5 x 768] -> mean + max over time -> mean over the windows."""
    wins = [dsp.windows(x) for x in signals]
    x, owner = np.concatenate(wins), np.repeat(np.arange(len(wins)), [len(w) for w in wins])
    out = np.zeros((len(x), net.vit.embed_dim * 5), np.float32)
    for i in range(0, len(x), batch):
        v = views(torch.from_numpy(x[i:i + batch]).to(device))
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            tokens = net.vit.forward_features(v)[:, 1:]
        f = to_frames(tokens.float())
        out[i:i + batch] = (f.mean(dim=1) + f.amax(dim=1)).cpu().numpy()
    sums = np.zeros((len(wins), out.shape[1]), np.float64)
    np.add.at(sums, owner, out)
    return (sums / np.bincount(owner)[:, None]).astype(np.float32)


def noise_track(rec_id: str, n: int, clips: list[np.ndarray]) -> np.ndarray:
    """Held-out noise clips one after another, the same for every encoder (seeded by the recording), at unit power over the recording."""
    rng = np.random.default_rng(int(hashlib.sha1(rec_id.encode()).hexdigest()[:8], 16))
    parts, total = [], 0
    while total < n:
        c = clips[int(rng.integers(len(clips)))]
        parts.append(c)
        total += len(c)
    t = np.concatenate(parts)[:n]
    return unit(t)


def noisy(x: np.ndarray, track: np.ndarray, snr: float) -> np.ndarray:
    return unit(x) + track * 10 ** (-snr / 20)


def people(rec: pd.DataFrame, x: np.ndarray, columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Recordings -> one row per person: the mean of their recordings' features."""
    codes, keys = pd.factorize(rec.patient, sort=True)
    sums = np.zeros((len(keys), x.shape[1]), np.float64)
    np.add.at(sums, codes, x)
    first = rec.groupby("patient", sort=True)[columns].first().reset_index()
    return first, (sums / np.bincount(codes)[:, None]).astype(np.float32)


def classifier(y: np.ndarray):
    multi = len(np.unique(y)) > 2
    chain = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, class_weight="balanced", max_iter=3000))
    inner = StratifiedKFold(3, shuffle=True, random_state=0)
    return GridSearchCV(chain, {"logisticregression__C": STRENGTHS}, cv=inner, scoring="roc_auc_ovr" if multi else "roc_auc", n_jobs=-1)


def scores(m, x: np.ndarray, classes: int) -> np.ndarray:
    p = m.predict_proba(x)
    return p[:, 1] if classes == 2 else p


def score(y: np.ndarray, p: np.ndarray) -> float:
    """AUROC (macro one-vs-rest for several classes); NaN when a bootstrap draw lacks a class."""
    try:
        if p.ndim == 1:
            return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        return float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=np.arange(p.shape[1])))
    except ValueError:
        return float("nan")


def out_of_fold(x: np.ndarray, y: np.ndarray, fold: np.ndarray, extra: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Every person scored by a classifier fitted without their fold; `extra` (the same people, other features: noisy) by the same models."""
    classes = len(np.unique(y))
    out = {k: np.zeros((len(y),) if classes == 2 else (len(y), classes)) for k in ["clean", *(extra or {})]}
    for k in np.unique(fold):
        tr = fold != k
        if len(np.unique(y[tr])) < classes:
            raise ValueError(f"fold {k}: the other folds lack a class")
        m = classifier(y[tr]).fit(x[tr], y[tr])
        out["clean"][~tr] = scores(m, x[~tr], classes)
        for name, z in (extra or {}).items():
            out[name][~tr] = scores(m, z[~tr], classes)
    return out


def bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], groups: np.ndarray, n: int, seed: int = 0) -> dict:
    """AUROC per encoder with a 95% interval, and every pair's difference on the same resampled people (paired)."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = {k: [] for k in preds}
    for _ in range(n):
        ix = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        for k, p in preds.items():
            draws[k].append(score(y[ix], p[ix]))
    draws = {k: np.array(v) for k, v in draws.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = {"auroc": {k: {"value": score(y, p), "ci95": [float(np.nanpercentile(draws[k], 2.5)), float(np.nanpercentile(draws[k], 97.5))]}
                         for k, p in preds.items()}, "difference": {}}
        for a, b in itertools.combinations(preds, 2):
            d = draws[b] - draws[a]
            out["difference"][f"{b} - {a}"] = {"value": score(y, preds[b]) - score(y, preds[a]),
                                               "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                                               "share_not_better": float(np.nanmean(d <= 0))}
    return out


def enough(mask: np.ndarray, y: np.ndarray) -> bool:
    """At least 10 people and two classes (always so on the real data; tests use a handful of recordings)."""
    return mask.sum() >= 10 and len(np.unique(y[mask])) > 1


def task_sets(kids: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (people mask, label)"""
    c, z = kids.dataset == "circor", kids.dataset == "zchsound"
    return {"circor_murmur": ((c & kids.patient_murmur.isin([0, 1])).to_numpy(), (kids.patient_murmur == 1).astype(int).to_numpy()),
            "circor_outcome": ((c & (kids.weight > 0)).to_numpy(), kids.pathology.to_numpy()),
            "zch_defect": (z.to_numpy(), kids.pathology.to_numpy()),
            "zch_type": ((z & (kids.type >= 0)).to_numpy(), kids.type.to_numpy())}


def main() -> None:
    from .adult import read as read_adults
    from .train import load_signals, read_manifest
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--work", type=Path, required=True, help="cardio.foundation's folder: prep.json and the held-out noise")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--encoders", nargs="+", required=True, help="name=checkpoint or folder; every pair is compared")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--depth", type=int, default=12, help="smaller only in tests")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = json.loads((a.work / "prep.json").read_text())
    views = Views(info["view_mean"], info["view_std"]).to(device)
    m = read_manifest(a.root)
    rec = m[m.fold != "test"].reset_index(drop=True)              # the locked test stays locked
    adults = read_adults(a.root) if (a.root / "adult_manifest.csv").exists() else None
    if adults is not None:
        adults = adults[adults.fold != "community"].reset_index(drop=True)   # confounded with the hospital, see cardio.adult
    signals = load_signals(rec, a.root)
    kid_x = [signals[r] for r in rec.rec_id]
    noise = np.load(a.work / "noise.npy", mmap_mode="r")
    nt = pd.read_csv(a.work / "noise.csv")
    clips = [np.asarray(noise[s:s + n], np.float32) for s, n in zip(nt.start[nt.part == "test"], nt.length[nt.part == "test"])]
    if not clips:
        raise FileNotFoundError("no held-out noise: ESC-50 fold 5 and FSDD speakers george, lucas (cardio.download --set foundation)")
    tracks = [noise_track(r, len(x), clips) for r, x in zip(rec.rec_id, kid_x)]
    adult_x = list(load_signals(adults, a.root).values()) if adults is not None else []

    feats = {}
    for spec in a.encoders:
        name, path = spec.split("=", 1)
        cache = a.out / f"features_{name}.npz"
        if cache.exists():
            feats[name] = dict(np.load(cache))
            continue
        net = M2D(3, a.depth, weights_file(Path(path))).to(device).eval()
        f = {"clean": features(net, views, kid_x, device, a.batch)}
        for snr in SNRS:
            f[f"{snr}dB"] = features(net, views, [noisy(x, t, snr) for x, t in zip(kid_x, tracks)], device, a.batch)
        if adult_x:
            f["adults"] = features(net, views, adult_x, device, a.batch)
        np.savez_compressed(cache, **f)
        feats[name] = f
        print(f"{name}: features of {len(kid_x)} children's and {len(adult_x)} adults' recordings", flush=True)
        del net
        torch.cuda.empty_cache() if device.type == "cuda" else None

    cols = ["dataset", "fold", "group", "pathology", "weight", "patient_murmur", "type"]
    names = list(feats)
    kids = {n: {k: people(rec, v, cols) for k, v in feats[n].items() if k != "adults"} for n in names}
    table = next(iter(kids.values()))["clean"][0]
    report = {"encoders": dict(s.split("=", 1) for s in a.encoders), "people": int(len(table)), "tasks": {}, "noise": {}}
    rows = []
    for task, (mask, y) in task_sets(table).items():
        if not enough(mask, y):
            print(task, "skipped: too few people", flush=True)
            continue
        fold, y, groups = table.fold.to_numpy()[mask], y[mask], table.group.to_numpy()[mask]
        preds = {}
        try:
            for n in names:
                extra = {f"{s}dB": kids[n][f"{s}dB"][1][mask] for s in SNRS} if task in NOISY_TASKS else None
                preds[n] = out_of_fold(kids[n]["clean"][1][mask], y, fold, extra)
        except ValueError as e:                                     # too few people (only on test data)
            print(task, "skipped:", e, flush=True)
            continue
        report["tasks"][task] = {"people": int(mask.sum()), "classes": np.bincount(y).tolist(),
                                 **bootstrap(y, {n: preds[n]["clean"] for n in names}, groups, a.bootstrap)}
        if task in NOISY_TASKS:
            report["noise"][task] = {f"{s}dB": bootstrap(y, {n: preds[n][f"{s}dB"] for n in names}, groups, a.bootstrap)
                                     for s in SNRS}
        print(task, {n: round(report["tasks"][task]["auroc"][n]["value"], 3) for n in names}, flush=True)
    for src, dst in (("circor_outcome", "zch_defect"), ("zch_defect", "circor_outcome")):
        sets = task_sets(table)
        (ms, ys), (md, yd) = sets[src], sets[dst]
        if not (enough(ms, ys) and enough(md, yd)):
            continue
        preds = {}
        for n in names:
            x = kids[n]["clean"][1]
            preds[n] = scores(classifier(ys[ms]).fit(x[ms], ys[ms]), x[md], 2)
        key = f"{src.split('_')[0]}_to_{dst.split('_')[0]}"
        report["tasks"][key] = {"people": int(md.sum()), "classes": np.bincount(yd[md]).tolist(),
                                **bootstrap(yd[md], preds, table.group.to_numpy()[md], a.bootstrap)}
        print(key, {n: round(report["tasks"][key]["auroc"][n]["value"], 3) for n in names}, flush=True)
    if adults is not None:
        grown = {n: people(adults, feats[n]["adults"], ["fold", "low"]) for n in names}
        t = grown[names[0]][0]
    if adults is not None and enough(np.ones(len(t), bool), t.low.to_numpy()):
        preds = {n: out_of_fold(grown[n][1], t.low.to_numpy(), t.fold.to_numpy())["clean"] for n in names}
        report["tasks"]["hfref_low_ef"] = {"people": int(len(t)), "classes": np.bincount(t.low).tolist(),
                                           **bootstrap(t.low.to_numpy(), preds, t.patient.to_numpy(), a.bootstrap)}
        print("hfref_low_ef", {n: round(report["tasks"]["hfref_low_ef"]["auroc"][n]["value"], 3) for n in names}, flush=True)
    for task, r in report["tasks"].items():
        rows.append({"task": task, "people": r["people"], **{n: round(r["auroc"][n]["value"], 3) for n in names},
                     **{d: round(v["value"], 3) for d, v in r["difference"].items()}})
    for task, by in report["noise"].items():
        for snr, r in by.items():
            rows.append({"task": f"{task} @ {snr}", "people": report["tasks"][task]["people"], **{n: round(r["auroc"][n]["value"], 3) for n in names},
                         **{d: round(v["value"], 3) for d, v in r["difference"].items()}})
    pd.DataFrame(rows).to_csv(a.out / "probe_table.csv", index=False)
    (a.out / "probe_report.json").write_text(json.dumps(report, indent=1))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
