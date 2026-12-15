"""How good is a recording: why an answer is "unclear". A poor recording asks for a new one; a good recording with a borderline sound
asks for a doctor. The two must not be mixed up.

The measures do not punish what a disease does:
- an irregular rhythm (atrial fibrillation) is not poor quality: nothing here looks at the regularity of the intervals;
- a murmur is not noise: it comes back in every beat, noise does not. The beats found by the segmentation (cardio.segment) are put on
  one phase axis (S1, systole, S2, diastole, as for the murmur description) and compared with each other:
  consistency   median correlation of each beat with the average of the others (heart sounds and murmurs repeat, noise does not)
  sync_snr_db   structure of the average beat against the beat-to-beat variation, in dB
  floor_db      mid-diastole against S1 in the heart band: a quiet pause between the beats is the plainest sign of a clean recording
  seg_conf      how sure the segmentation is, frame by frame
  coverage      share of the recording inside whole beats
  hf_share_db   power above 400 Hz against the heart band: rubbing of the stethoscope, crackle
The rule that turns them into "good / poor" is fitted on expert labels the segmentation never saw (PhysioNet 2016, part b: 122 poor of
490), and checked on part f, on the CirCor children whose murmur the cardiologist could not judge, and on recordings with held-out
household noise and speech mixed in.

  python -m cardio.quality extract --root data --out runs/quality --segnet runs/segnet_run/segnet --noise data/noise_heldout
  python -m cardio.quality fit --out runs/quality
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import murmur as mm
from . import segment as sg

FEATURES = ["consistency", "sync_snr_db", "floor_db", "seg_conf", "coverage", "hf_share_db"]
# The rule (runs/quality, GitHub compute workflow): beat consistency alone. Together the six measures add nothing (out of fold:
# 0.835 against 0.827 for noise, 0.817 against 0.814 for the cardiologists' "cannot judge"). Below 0.55 a recording is poor: 7% of the
# clean recordings with a clear answer, 68% of the answers made unclear by noise at 0 dB, 46% at 5 dB.
POOR_BELOW = 0.55


def judge(consistency: float | None) -> str:
    """"good" or "poor"; fewer than three whole beats is poor."""
    return "good" if consistency is not None and np.isfinite(consistency) and consistency >= POOR_BELOW else "poor"
HEART_HZ = (25.0, 400.0)
MID_DIASTOLE = slice(mm.EDGES[3] + 8, mm.EDGES[3] + 24)        # the middle half of diastole: after S2's tail, before the next S1
S1_BINS = slice(mm.EDGES[0], mm.EDGES[1])


def measure(x: np.ndarray, post: np.ndarray, states: np.ndarray) -> dict:
    """The quality measures of one conditioned 2 kHz recording, from the segmentation's frame posteriors and decoded states."""
    spec = mm.spectrogram(x)                                    # log10 power [64 mel, 100 frames per second]
    n = min(spec.shape[1], len(states), len(post))
    spec, states, post = spec[:, :n], states[:n], post[:n]
    hz = mm.mel_centres()
    band = (hz >= HEART_HZ[0]) & (hz <= HEART_HZ[1])
    power = 10 ** spec
    out = {"seconds": len(x) / 2000, "seg_conf": float(post.max(axis=1).mean()) if n else np.nan,
           "hf_share_db": float(10 * np.log10(power[~band].mean() / (power[band].mean() + 1e-12) + 1e-12)) if n else np.nan}
    beats, _ = mm.aligned_beats(spec, states)
    out["beats"] = len(beats)
    inside = sum(b.end - b.s1 for b in sg.beats(states))
    out["coverage"] = float(min(inside / max(n, 1), 1.0))
    if len(beats) < 3:
        out.update(consistency=np.nan, sync_snr_db=np.nan, floor_db=np.nan)
        return out
    a = 10 * np.stack(beats)[:, band]                           # dB, [beats, heart-band mel, phases]
    k = len(a)
    flat = a.reshape(k, -1)
    total = flat.sum(axis=0)
    corr = [np.corrcoef(flat[i], (total - flat[i]) / (k - 1))[0, 1] for i in range(k)]
    out["consistency"] = float(np.nanmedian(corr))
    template, noise = flat.mean(axis=0), flat.var(axis=0, ddof=1).mean()
    signal = max(template.var() - noise / k, 1e-6)              # the average still holds noise / k of the variation
    out["sync_snr_db"] = float(10 * np.log10(signal / (noise + 1e-12)))
    out["floor_db"] = float(np.median(a[:, :, MID_DIASTOLE].mean(axis=(1, 2)) - a[:, :, S1_BINS].mean(axis=(1, 2))))
    return out


# ---------- data for fitting and checking the rule

NETS, CLIPS = None, None


def start(segnet: str, noise: str | None) -> None:
    """Once per worker: the five fold networks of the segmentation (out of fold where they learnt) and the held-out noise."""
    global NETS, CLIPS
    import torch
    torch.set_num_threads(1)
    from .auscultation import SegNetEnsemble
    device = "cuda" if torch.cuda.is_available() else "cpu"           # on a GPU (Kaggle) the network part is almost free
    NETS = {int(p.parent.name[4:]): SegNetEnsemble.load([p], device) for p in sorted(Path(segnet).glob("fold*/model.pt"))}
    if noise:
        from .noise_eval import clips
        CLIPS = clips(Path(noise), part="test")


def one(item: dict) -> dict:
    from .probe import noise_track, noisy
    from .train import load_signal
    x = load_signal(item["rec_id"], item["path"], Path(item["cache"]))
    if item["snr"] is not None:
        x = noisy(x, noise_track(item["rec_id"], len(x), CLIPS), item["snr"])
    post, _ = NETS[item["net"]](x)
    states = sg.decode(post, min_cycle=sg.ADULT_MIN_CYCLE if item["adult"] else sg.MIN_CYCLE)
    keep = {k: item[k] for k in ("rec_id", "patient", "set", "part", "fold", "label", "snr", "net")}
    return {**keep, **measure(x, post, states)}


def physionet(root: Path) -> pd.DataFrame:
    rows = []
    for ref in sorted(root.rglob("REFERENCE-SQI.csv")):
        if not ref.parent.name.startswith("training-"):
            continue
        for line in ref.read_text().split():
            rec, _, sqi = line.split(",")
            rows.append({"rec_id": f"physionet2016/{rec}", "path": str(ref.parent / f"{rec}.wav"), "set": "physionet2016",
                         "part": ref.parent.name[-1], "fold": "", "label": int(sqi == "0"), "adult": True})
    return pd.DataFrame(rows)


def extract(a) -> None:
    from .train import read_manifest
    a.out.mkdir(parents=True, exist_ok=True)
    folds = sorted(int(p.parent.name[4:]) for p in a.segnet.glob("fold*/model.pt"))
    items = []
    pn = physionet(a.root)
    for r in (pn[pn.part.isin(a.physionet_parts)] if len(pn) else pn).itertuples():  # parts b and f: no segmentation network ever learnt them
        items.append({**r._asdict(), "patient": r.rec_id, "net": folds[0], "snr": None})
    m = read_manifest(a.root)
    dev = m[m.fold != "test"]
    unknown = dev.patient_murmur == 2                          # the cardiologist could not tell whether there is a murmur
    for r in dev.itertuples():
        net = int(r.fold) if r.dataset == "circor" else folds[0]  # CirCor: the network that never saw this child; ZCHSound: none did
        base = {"rec_id": r.rec_id, "path": r.path, "set": r.dataset, "part": "", "fold": r.fold, "adult": False, "net": net, "patient": r.patient,
                "label": int(unknown[r.Index]) if r.dataset == "circor" else -1}
        items.append({**base, "snr": None})
    rng = np.random.default_rng(0)
    # whole children, as the server answers for a child from all their points; the same noise level on every recording of the child
    kids = rng.choice(np.sort(dev.patient.unique()), size=min(a.noisy, dev.patient.nunique()), replace=False) if a.noise else []
    noisy_ids = set(dev.rec_id[dev.patient.isin(set(kids))])
    pd.DataFrame({"patient": kids}).to_csv(a.out / "noisy_children.csv", index=False)   # the same children for cardio.noise_eval
    for it in [i for i in items if i["rec_id"] in noisy_ids]:
        items += [{**it, "snr": s} for s in (10, 5, 0)]
    for it in items:
        it["cache"] = str(a.root / "cache")
    print(f"{len(items)} recordings to measure", flush=True)
    with sg.pool(a.workers, start, (str(a.segnet), str(a.noise) if a.noise else None)) as ex:
        rows = list(ex.map(one, items, chunksize=8))
    pd.DataFrame(rows).to_csv(a.out / "quality_features.csv", index=False)
    print("written", a.out / "quality_features.csv", flush=True)


# ---------- the rule and its checks

BETTER_HIGH = {"consistency": True, "sync_snr_db": True, "floor_db": False, "seg_conf": True, "coverage": True, "hf_share_db": False}
FALSE_POOR = 0.10           # at most this share of clean clinical recordings may be called poor


def badness(t: pd.DataFrame, f: str) -> np.ndarray:
    """A feature turned so that larger means worse; no beats at all is the worst."""
    v = t[f].to_numpy(dtype=float)
    v = -v if BETTER_HIGH[f] else v
    return np.where(np.isnan(v), np.inf, v)


def auroc(bad: np.ndarray, poor: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(bad)
    bad = np.where(ok, bad, np.nanmax(np.where(ok, bad, np.nan)) + 1)
    return float(roc_auc_score(poor, bad)) if len(np.unique(poor)) == 2 else float("nan")


def fit(a) -> None:
    t = pd.read_csv(a.out / "quality_features.csv", dtype={"fold": str, "part": str}, keep_default_na=False, na_values=[""])
    kids = t[t.set.isin(["circor", "zchsound"])]
    clean, noisy = kids[kids.snr.isna()], kids[kids.snr.notna()]
    paired = kids[kids.rec_id.isin(set(noisy.rec_id))]
    report = {"recordings": int(len(t)), "features": {}}
    for f in FEATURES:
        r = {}
        for snr in (10, 5, 0):
            sub = paired[paired.snr.isna() | (paired.snr == snr)]
            r[f"noise {snr} dB vs clean"] = auroc(badness(sub, f), sub.snr.notna().to_numpy().astype(int))
        c = clean[clean.set == "circor"]
        r["CirCor: cardiologist could not judge"] = auroc(badness(c, f), (c.label == 1).to_numpy().astype(int))
        pn = t[t.set == "physionet2016"]
        if len(pn):
            r["PhysioNet b, f: experts' poor"] = auroc(badness(pn, f), pn.label.to_numpy().astype(int))
        report["features"][f] = {k: round(v, 3) for k, v in r.items()}
    print(pd.DataFrame(report["features"]).T.to_string())
    (a.out / "quality_report.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--root", type=Path, default=Path("data"))
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--segnet", type=Path, required=True)
    e.add_argument("--noise", type=Path, help="held-out noise for the noisy copies")
    e.add_argument("--noisy", type=int, default=250, help="development children whose recordings also get noisy copies at 10, 5, 0 dB")
    e.add_argument("--physionet-parts", nargs="*", default=["b", "f"])
    e.add_argument("--workers", type=int, default=3)
    f = sub.add_parser("fit")
    f.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    extract(a) if a.command == "extract" else fit(a)


if __name__ == "__main__":
    main()
