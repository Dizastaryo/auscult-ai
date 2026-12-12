"""How well the measured murmur (cardio.murmur) matches the cardiologists' description, on CirCor's development people with a murmur.

Segmentation: the annotated one ("--states truth": the ceiling of the method), the logistic baseline ("lr"), or the network's
out-of-fold posteriors ("net", a folder of segment_net). Each attribute is learnt by a small logistic regression from the measurements of
the point where the murmur is loudest; five-fold cross-validation by person, with the folds of the manifest, never the locked test.
Metric: the mean recall over the classes (unweighted mean sensitivity, UMS), as in Nogueira et al. 2026, here among people WITH a
murmur only: a "normal" class would make it look better than it is.

    python -m cardio.murmur_eval --root data --states truth
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import murmur as mm
from . import segment as sg
from .dsp import load
from .segment_net import circor_folder, circor_patients, recordings

ATTRIBUTES = {
    "timing": ("Systolic murmur timing", {"Early-systolic": "early", "Mid-systolic": "mid", "Holosystolic": "holo"}),
    "shape": ("Systolic murmur shape", {"Decrescendo": "decrescendo", "Diamond": "diamond", "Plateau": "plateau"}),
    "grade": ("Systolic murmur grading", {"I/VI": "I", "II/VI": "II", "III/VI": "III"}),
    "loud": ("Systolic murmur grading", {"I/VI": "soft", "II/VI": "soft", "III/VI": "loud"}),
    "pitch": ("Systolic murmur pitch", {"Low": "low", "Medium": "medium", "High": "high"}),
    "quality": ("Systolic murmur quality", {"Harsh": "harsh", "Blowing": "blowing"}),
}
POINTS = ("AV", "PV", "TV", "MV")


def measure(item) -> dict:
    rec_id, wav, mode, posts = item
    x = load(wav)
    n = len(x) // 20
    murmur = None
    if mode == "truth":
        states = sg.circor_labels(Path(wav).with_suffix(".tsv"), n)
    elif mode == "lr":
        states = sg.decode(posts[:n])                                  # the logistic baseline's out-of-fold posteriors
    else:
        post = posts
        murmur = post[:, 4].astype(np.float32) if post.shape[1] > 4 else None
        states = sg.decode(post[:, :4].astype(np.float64))
    d = mm.describe_recording(x, states, murmur)
    return {"rec_id": rec_id, **({k: v for k, v in zip(mm.NAMES, d.vector())} if d else {}), "beats": d.beats if d else 0}


def baseline_posteriors(root: Path, wanted: set, workers: int) -> dict:
    """The logistic baseline's posteriors for the wanted recordings, each from a model fit on the other folds (as it will work: never
    on the recording's own labels)."""
    from .segment_eval import circor_items, features, fit
    items = circor_items(root)
    data = features(items, workers)
    out = {}
    for k in sorted(items.fold.unique()):
        model, _ = fit(data, items.rec_id[items.fold != k])
        for r in items.rec_id[(items.fold == k) & items.rec_id.isin(wanted)]:
            out[r] = model.predict_proba(data[r][0].astype(np.float32))
    return out


def loudest(group: pd.DataFrame) -> pd.Series:
    """The point where the murmur is loudest: the highest energy against the tones among the four points."""
    g = group.dropna(subset=["vs_tones_db"])
    g = g[g.location.isin(POINTS)]
    if g.empty:
        return pd.Series(dtype=float)
    return g.loc[g.vs_tones_db.idxmax()]


def fused(group: pd.DataFrame) -> pd.Series:
    """What a cardiologist hears at all four points: the loudest point's measurements, and their mean over the points."""
    top = loudest(group)
    if top.empty:
        return top
    g = group.dropna(subset=["vs_tones_db"])
    mean = g[mm.NAMES].mean().add_prefix("all_")
    return pd.concat([top, mean])


FEATURES = mm.NAMES + [f"all_{n}" for n in mm.NAMES]


def ums(y: np.ndarray, pred: np.ndarray) -> float:
    classes = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in classes]))


def crossval(table: pd.DataFrame, target: str, seed: int = 0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t = table.dropna(subset=[target, *FEATURES])
    pred = np.empty(len(t), dtype=object)
    for k in sorted(t.fold.unique()):
        train, test = t.fold != k, t.fold == k
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))
        model.fit(t.loc[train, FEATURES].values, t.loc[train, target].values)
        pred[test.values] = model.predict(t.loc[test, FEATURES].values)
    table.loc[t.index, f"{target}_pred"] = pred
    y = t[target].values
    rng = np.random.default_rng(seed)
    boots = [ums(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(500))]
    confusion = pd.crosstab(pd.Series(y, name="truth"), pd.Series(pred, name="model")).to_dict()
    return {"n": int(len(t)), "ums": ums(y, pred), "ums_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "chance": 1 / len(np.unique(y)), "classes": {c: int((y == c).sum()) for c in np.unique(y)}, "confusion": confusion}


def with_normal_class(per_patient: pd.DataFrame, patients: pd.DataFrame, detector: Path, root: Path) -> dict:
    """The protocol of Nogueira et al. 2026: every child of CirCor with a known murmur status, "normal" as one more class of every
    attribute. Our system answers "normal" when the children's network (out of fold) hears no murmur, otherwise the description.
    Comparable with their 86-94% UMS; the honest number is the one among children with a murmur."""
    from .metrics import patient_table
    rec = pd.concat([pd.read_csv(f, dtype={"fold": str}, keep_default_na=False) for f in sorted(detector.glob("fold*/oof.csv"))])
    rec = rec[rec.dataset == "circor"]
    t = patient_table(rec).reset_index()
    t["pid"] = [int(str(x).split("/")[1]) for x in t.patient]
    t = t[t.fold != "test"].set_index("pid")
    status = patients.Murmur.reindex(t.index)
    t = t[status.isin(["Present", "Absent"])]
    # the murmur threshold: the one that balances sensitivity and specificity out of fold (no test involved)
    y = (patients.Murmur.reindex(t.index) == "Present").to_numpy()
    grid = np.quantile(t.p_present, np.linspace(0.05, 0.95, 91))
    best = max(grid, key=lambda g: ((t.p_present >= g)[y].mean() + (t.p_present < g)[~y].mean()))
    heard = t.p_present >= best
    out = {"murmur_threshold": float(best), "children": int(len(t)),
           "murmur_detection_ums": float(((heard & y).sum() / y.sum() + (~heard & ~y).sum() / (~y).sum()) / 2)}
    for name in ATTRIBUTES:
        if name not in per_patient or name == "grade":
            continue
        truth = pd.Series("normal", index=t.index, dtype=object)
        described = per_patient[name].dropna()
        truth[described.index.intersection(truth.index)] = described
        truth = truth[(patients.Murmur.reindex(truth.index) == "Absent") | truth.index.isin(described.index)]
        pred = pd.Series("normal", index=truth.index, dtype=object)
        cv = per_patient.get(f"{name}_pred")
        if cv is not None:
            idx = truth.index.intersection(cv.dropna().index)
            pred[idx] = cv[idx]
        pred[~heard.reindex(truth.index).fillna(False).to_numpy()] = "normal"
        out[name] = {"ums_with_normal": ums(truth.to_numpy(), pred.to_numpy()), "n": int(len(truth))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--states", choices=("truth", "lr", "net"), default="truth")
    ap.add_argument("--net", type=Path, help="segment_net output folder with fold*/oof.npz")
    ap.add_argument("--out", type=Path, default=Path("runs/murmur"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--detector", type=Path, help="the children's network run (fold*/oof.csv): adds the protocol with a 'normal' class")
    a = ap.parse_args()
    folder = circor_folder(a.root)
    patients = circor_patients(folder)
    rec = recordings(a.root)
    rec["patient"] = [int(r.split("/")[1].split("_")[0]) for r in rec.rec_id]
    rec["location"] = [r.split("_")[1] for r in rec.rec_id]
    present = set(patients.index[patients.Murmur == "Present"])
    rec = rec[rec.patient.isin(present)]
    posts = {}
    if a.states == "lr":
        posts = baseline_posteriors(a.root, set(rec.rec_id), a.workers)
    if a.states == "net":
        for f in sorted(a.net.glob("fold*/oof.npz")):
            with np.load(f) as z:
                posts.update({k.replace("__", "/"): z[k] for k in z.files})
        rec = rec[rec.rec_id.isin(posts)]
    items = [(r.rec_id, r.wav, a.states, posts.get(r.rec_id)) for r in rec.itertuples()]
    with ProcessPoolExecutor(a.workers) as ex:
        measured = pd.DataFrame(ex.map(measure, items, chunksize=8))
    table = rec.merge(measured, on="rec_id")
    per_patient = table.groupby("patient").apply(fused, include_groups=False).dropna(how="all")
    per_patient = per_patient.join(patients, how="left")
    per_patient["fold"] = table.groupby("patient").fold.first()
    report = {"states": a.states, "recordings": int(len(table)), "patients": int(len(per_patient)),
              "beats_median": float(table.beats.median())}
    for name, (column, mapping) in ATTRIBUTES.items():
        per_patient[name] = per_patient[column].map(mapping)
        report[name] = crossval(per_patient, name)
    if a.detector:
        report["with_normal_class"] = with_normal_class(per_patient, patients, a.detector, a.root)
    truth_point = per_patient["Most audible location"]
    ok = truth_point.isin(POINTS)
    report["loudest_point"] = {"n": int(ok.sum()), "accuracy": float((per_patient.location[ok] == truth_point[ok]).mean()),
                               "chance": 0.25}
    a.out.mkdir(parents=True, exist_ok=True)
    per_patient.to_csv(a.out / f"patients_{a.states}.csv")
    (a.out / f"report_{a.states}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "confusion"}) for k, v in report.items()},
                     indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
