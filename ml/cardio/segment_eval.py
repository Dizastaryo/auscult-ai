"""Segmentation on real recordings. Five-fold cross-validation over CirCor's development people (the locked test stays closed), then the
external test: trained on all of CirCor's development people, judged on PhysioNet 2016's hand-corrected annotations (other stethoscopes,
mostly adults). The frame model is the logistic baseline (segment.envelopes) or a network's posteriors saved by segment_net.

    python -m cardio.segment_eval --root data
"""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import segment as sg
from .dsp import load
from .segment_net import recordings

PHYSIONET = "classification-of-heart-sound-recordings-the-physionet-computing-in-cardiology-challenge-2016-1.0.0"


def circor_items(root: Path) -> pd.DataFrame:
    """CirCor's development recordings (the locked test stays closed), found by name in the dataset's folder: local and Kaggle alike."""
    m = recordings(root)
    m["labels"] = [w.with_suffix(".tsv") for w in m.wav]
    return m[["rec_id", "group", "fold", "wav", "labels"]]


def physionet_items(root: Path) -> pd.DataFrame:
    """PhysioNet 2016 recordings that have a hand-corrected annotation (training-a ... training-f)."""
    wavs = {w.stem: w for w in root.rglob("*.wav") if re.fullmatch(r"[a-f]\d{4,5}", w.stem)}
    rows = []
    for mat in sorted(root.rglob("*_StateAns.mat")):
        rec = mat.name.replace("_StateAns.mat", "")
        if rec in wavs and "hand_corrected" in str(mat).replace("\\", "/") or (rec in wavs and "physionet2016_segmentation" in str(mat)):
            rows.append({"rec_id": f"physionet/{rec}", "group": rec, "fold": f"training-{rec[0]}", "wav": wavs[rec], "labels": mat})
    return pd.DataFrame(rows).drop_duplicates("rec_id")


def prepare(item) -> tuple[str, np.ndarray, np.ndarray]:
    rec_id, wav, labels = item
    x = load(wav)
    f = sg.with_context(sg.envelopes(x)).astype(np.float16)
    reader = sg.circor_labels if str(labels).endswith(".tsv") else sg.physionet_labels
    return rec_id, f, reader(Path(labels), len(f))


def features(items: pd.DataFrame, workers: int) -> dict:
    with ProcessPoolExecutor(workers) as ex:
        return {r: (f, y) for r, f, y in ex.map(prepare, zip(items.rec_id, items.wav, items.labels), chunksize=16)}


def fit(data: dict, recs, per_class: int = 40000, seed: int = 0):
    """Multinomial logistic regression on frames sampled evenly from the four states."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    X = np.concatenate([data[r][0] for r in recs]).astype(np.float32)
    y = np.concatenate([data[r][1] for r in recs])
    keep = []
    for s in range(4):
        idx = np.flatnonzero(y == s)
        keep.append(rng.choice(idx, min(per_class, len(idx)), replace=False))
    keep = np.concatenate(keep)
    model = LogisticRegression(max_iter=500, C=1.0).fit(X[keep], y[keep])
    prior = np.bincount(y[y >= 0], minlength=4) / (y >= 0).sum()
    return model, prior


def judge(item) -> dict:
    rec_id, post, prior, y = item
    pred = sg.decode(post, prior=np.full(4, 0.25))          # the model was fit on balanced frames: its prior is uniform
    out = {"rec_id": rec_id, "frames": int((y >= 0).sum()), "frame_hits": int(((pred == y) & (y >= 0)).sum())}
    for name, which in (("s1", sg.S1), ("s2", sg.S2)):
        out[f"{name}_tp"], out[f"{name}_pred"], out[f"{name}_ref"] = sg.event_f1(pred, y, which)
    ref_beats = sg.summary(np.where(y >= 0, y, sg.DIA).astype(np.int8)) if (y >= 0).mean() > 0.9 else {"bpm": None}
    got = sg.summary(pred)
    out["bpm_ref"], out["bpm_pred"] = ref_beats.get("bpm"), got.get("bpm")
    return out


def score(rows: pd.DataFrame) -> dict:
    out = {}
    for name in ("s1", "s2"):
        out[name.upper()] = sg.f1(int(rows[f"{name}_tp"].sum()), int(rows[f"{name}_pred"].sum()), int(rows[f"{name}_ref"].sum()))
    out["frame_accuracy"] = float(rows.frame_hits.sum() / rows.frames.sum())
    both = rows.dropna(subset=["bpm_ref", "bpm_pred"])
    if len(both):
        out["bpm_abs_error_median"] = float((both.bpm_pred - both.bpm_ref).abs().median())
        out["bpm_within_5"] = float(((both.bpm_pred - both.bpm_ref).abs() <= 5).mean())
    out["recordings"] = int(len(rows))
    return out


def bootstrap_ci(rows: pd.DataFrame, key: str, n: int = 500, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = rows.iloc[rng.integers(0, len(rows), len(rows))]
        vals.append(score(s)[key]["f1"])
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def run(data: dict, model, prior, recs, workers: int) -> pd.DataFrame:
    items = []
    for r in recs:
        f, y = data[r]
        items.append((r, model.predict_proba(f.astype(np.float32)), prior, y))
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(ex.map(judge, items, chunksize=8))


def judge_posteriors(items: list[tuple], workers: int) -> pd.DataFrame:
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(ex.map(judge, items, chunksize=8))


def network(a) -> dict:
    """The network's out-of-fold posteriors on CirCor, and the five fold networks together on PhysioNet 2016."""
    import torch
    from .segment_net import SegNet, posteriors
    circor = circor_items(a.root)
    rows = []
    for f in sorted(a.net.glob("fold*/oof.npz")):
        with np.load(f) as z:
            post = {k.replace("__", "/"): z[k].astype(np.float32) for k in z.files}
        sub = circor[circor.rec_id.isin(post)]
        items = []
        for r in sub.itertuples():
            p = post[r.rec_id]
            items.append((r.rec_id, p[:, :4], np.full(4, 0.25), sg.circor_labels(r.labels, len(p))))
        rows.append(judge_posteriors(items, a.workers).assign(fold=f.parent.name))
    cv = pd.concat(rows)
    report = {"circor_cv": score(cv) | {"S1_ci95": bootstrap_ci(cv, "S1"), "S2_ci95": bootstrap_ci(cv, "S2")}}
    physio = physionet_items(a.root)
    if len(physio):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = []
        for w in sorted(a.net.glob("fold*/model.pt")):
            m = SegNet().to(device)
            m.load_state_dict(torch.load(w, map_location=device, weights_only=True))
            models.append(m.eval())
        items = []
        for r in physio.itertuples():
            x = load(r.wav)
            p = np.mean([posteriors(m, x, device)[0] for m in models], axis=0)
            items.append((r.rec_id, p, np.full(4, 0.25), sg.physionet_labels(r.labels, len(p))))
        ext = judge_posteriors(items, a.workers)
        ext["part"] = [r.split("/")[1][0] for r in ext.rec_id]
        report["physionet_external"] = score(ext) | {"S1_ci95": bootstrap_ci(ext, "S1"), "S2_ci95": bootstrap_ci(ext, "S2"),
                                                       "by_part": {p: score(g) for p, g in ext.groupby("part")}}
        ext.to_csv(a.out / "physionet_rows_net.csv", index=False)
    cv.to_csv(a.out / "circor_cv_rows_net.csv", index=False)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/segmentation"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--net", type=Path, help="a segment_net output folder: judge the network instead of the logistic baseline")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.net:
        report = network(a)
        (a.out / "network_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return
    circor = circor_items(a.root)
    data = features(circor, a.workers)
    folds = []
    for k in sorted(circor.fold.unique()):
        train = circor.rec_id[circor.fold != k]
        model, prior = fit(data, train)
        folds.append(run(data, model, prior, circor.rec_id[circor.fold == k], a.workers).assign(fold=k))
        print(f"fold {k}: {score(folds[-1])}", flush=True)
    cv = pd.concat(folds)
    report = {"circor_cv": score(cv) | {"S1_ci95": bootstrap_ci(cv, "S1"), "S2_ci95": bootstrap_ci(cv, "S2")}}
    physio = physionet_items(a.root)
    if len(physio):
        model, prior = fit(data, circor.rec_id)
        import pickle
        with open(a.out / "baseline_model.pkl", "wb") as f:            # for the ECG check (segment_hfref) and the server
            pickle.dump(model, f)
        del data                                       # 4 GB laptops: CirCor's frames go before PhysioNet's come
        pdata = features(physio, a.workers)
        ext = run(pdata, model, prior, physio.rec_id, a.workers)
        ext["part"] = [r.split("/")[1][0] for r in ext.rec_id]
        report["physionet_external"] = score(ext) | {"S1_ci95": bootstrap_ci(ext, "S1"), "S2_ci95": bootstrap_ci(ext, "S2"),
                                                       "by_part": {p: score(g) for p, g in ext.groupby("part")}}
        ext.to_csv(a.out / "physionet_rows.csv", index=False)
    cv.to_csv(a.out / "circor_cv_rows.csv", index=False)
    (a.out / "baseline_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
