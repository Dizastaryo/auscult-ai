"""Adults: valve disease and "abnormal heart sound", on frozen features of the heart-sound foundation model (no GPU needed).

Data: BMD-HS (Dhaka, 108 adults; aortic stenosis AS, aortic regurgitation AR, mitral regurgitation MR, mitral stenosis MS, normal) and
PhysioNet 2016 (3240 recordings of six databases, normal / abnormal). The encoder saw these recordings without labels in pre-training.

The honest questions, decided before the run:
  1. another database: PhysioNet 2016, trained on five databases and tested on the sixth, every one in turn (its people are not
     identified, so a random split would put one person on both sides);
  2. another hospital and device: trained on PhysioNet 2016, tested on BMD-HS (any valve disease against normal), and the reverse;
  3. inside BMD-HS, by people, repeated cross-validation: any valve disease, and each lesion against all others.
Controls: "simple" (level, crest, spectrum shape of the recording, nothing about beats): in BMD-HS the healthy differ from the ill by the
recording itself, so a high number inside one set proves nothing alone; and the AudioSet M2D the heart model started from.
Rule for the product: an adult "valve disease" answer is offered only if question 1 (mean over databases) and question 2 (tested on
BMD-HS) both reach AUROC 0.80 and beat the simple features. Otherwise it stays a research result.

  python -m cardio.adult_valve extract --root data --out runs/valve --encoders heart=encoder.pth audioset=data/m2d
  python -m cardio.adult_valve evaluate --out runs/valve
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import SAMPLE_RATE, WINDOW

LESIONS = ("AS", "AR", "MR", "MS")
EDGES_HZ = (25, 50, 80, 120, 180, 260, 400, 600, 800)


def table(root: Path) -> pd.DataFrame:
    rows = []
    for csv in root.rglob("train.csv"):
        if not (csv.parent / "additional_metadata.csv").exists():
            continue
        t = pd.read_csv(csv).dropna(subset=[*LESIONS, "N"])
        for r in t.itertuples():
            for k in range(1, 9):
                name = getattr(r, f"recording_{k}")
                wav = csv.parent / "train" / f"{name}.wav"
                if isinstance(name, str) and wav.exists():
                    rows.append({"rec_id": f"bmdhs/{name}", "path": str(wav), "set": "bmdhs", "part": "bmdhs", "patient": f"bmdhs/{r.patient_id}",
                                 "abnormal": int(r.N == 0), **{x: int(getattr(r, x)) for x in LESIONS}})
    for ref in sorted(root.rglob("REFERENCE.csv")):
        if ref.parent.name.startswith("training-"):
            for line in ref.read_text().split():
                rec, y = line.split(",")[:2]
                rows.append({"rec_id": f"physionet2016/{rec}", "path": str(ref.parent / f"{rec}.wav"), "set": "physionet2016",
                             "part": ref.parent.name[-1], "patient": f"physionet2016/{rec}", "abnormal": int(y == "1"), **{x: -1 for x in LESIONS}})
    return pd.DataFrame(rows).drop_duplicates("rec_id").reset_index(drop=True)


def linked(t: pd.DataFrame, digests: list[str]) -> pd.Series:
    """People who share a bit-identical recording are one group: they never sit on both sides of a split."""
    parent = {p: p for p in t.patient}

    def find(p):
        while parent[p] != p:
            p = parent[p]
        return p

    first = {}
    for p, d in zip(t.patient, digests):
        if d in first:
            parent[find(p)] = find(first[d])
        first.setdefault(d, p)
    return t.patient.map(find)


def simple(x: np.ndarray) -> np.ndarray:
    """What the recording is like without listening to the heart: level, crest, steadiness, share of power per band."""
    x = x.astype(np.float64)
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    bands = np.array([p[(f >= a) & (f < b)].sum() for a, b in zip(EDGES_HZ, EDGES_HZ[1:])])
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    env = np.abs(x[:len(x) // 200 * 200]).reshape(-1, 200).mean(1) + 1e-9
    return np.array([np.log(rms), np.log(np.abs(x).max() / rms + 1e-9), np.log(np.quantile(env, 0.9) / np.quantile(env, 0.1)),
                     np.log(len(x)), *np.log(bands / (bands.sum() + 1e-12) + 1e-9)], np.float32)


def windows(x: np.ndarray) -> np.ndarray:
    """Whole 5 s windows without overlap: half the work of the training windows, enough for a mean over the recording."""
    if len(x) < WINDOW:
        x = np.tile(x, WINDOW // max(len(x), 1) + 1)[:WINDOW]
    n = len(x) // WINDOW
    return x[:n * WINDOW].reshape(n, WINDOW)


@torch.no_grad()
def encode(net, views, signals: list[np.ndarray], batch: int = 32) -> np.ndarray:
    import time
    from .foundation import to_frames
    wins = [windows(x) for x in signals]
    x, owner = np.concatenate(wins), np.repeat(np.arange(len(wins)), [len(w) for w in wins])
    out, t0 = np.zeros((len(x), 5 * 768), np.float32), time.time()
    for i in range(0, len(x), batch):
        f = to_frames(net.vit.forward_features(views(torch.from_numpy(x[i:i + batch].copy())))[:, 1:].float())
        out[i:i + batch] = (f.mean(dim=1) + f.amax(dim=1)).numpy()
        if i // batch % 50 == 0:
            print(f"  {i}/{len(x)} windows, {time.time() - t0:.0f} s", flush=True)
    sums = np.zeros((len(wins), out.shape[1]), np.float64)
    np.add.at(sums, owner, out)
    return (sums / np.bincount(owner)[:, None]).astype(np.float32)


def extract(a) -> None:
    from . import dsp
    from .foundation import Views
    from .model import M2D
    from .probe import weights_file
    a.out.mkdir(parents=True, exist_ok=True)
    t = table(a.root)
    if a.limit:
        t = t.groupby("part", group_keys=False).head(a.limit).reset_index(drop=True)
    print(t.groupby(["set", "part"]).abnormal.agg(["size", "sum"]).to_string(), flush=True)
    signals = [dsp.load(p) for p in t.path]
    t["group"] = linked(t, [hashlib.sha1(s.tobytes()).hexdigest() for s in signals])
    t.drop(columns="path").to_csv(a.out / "recordings.csv", index=False)
    np.save(a.out / "features_simple.npy", np.stack([simple(s) for s in signals]))
    named = {s.split("=", 1)[0]: weights_file(Path(s.split("=", 1)[1])) for s in a.encoders}
    heart = torch.load(named["heart"], map_location="cpu", weights_only=True)
    views = Views(heart["view_mean"], heart["view_std"])            # the same input for every encoder
    for name, w in named.items():
        if a.only and name != a.only:
            continue
        print(name, w, flush=True)
        np.save(a.out / f"features_{name}.npy", encode(M2D(3, 12, w).eval(), views, signals, a.batch))


# ---------- evaluation

def model(y: np.ndarray, groups: np.ndarray):
    """Regularised logistic regression; its strength from an inner cross-validation that keeps groups whole."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    chain = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups))
    return GridSearchCV(chain, {"logisticregression__C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}, cv=inner, scoring="roc_auc", n_jobs=-1)


def by_person(t: pd.DataFrame, x: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    codes, _ = pd.factorize(t.patient, sort=True)
    sums = np.zeros((codes.max() + 1, x.shape[1]))
    np.add.at(sums, codes, x)
    return t.groupby("patient", sort=True).first().reset_index(), sums / np.bincount(codes)[:, None]


def evaluate(a) -> None:
    from sklearn.model_selection import StratifiedGroupKFold
    from .probe import bootstrap
    t = pd.read_csv(a.out / "recordings.csv")
    feats = {f.stem.replace("features_", ""): np.load(f) for f in sorted(a.out.glob("features_*.npy"))}
    names = [n for n in ("simple", "audioset", "heart") if n in feats]
    pn, bm = (t.set == "physionet2016").to_numpy(), (t.set == "bmdhs").to_numpy()
    report, rows = {}, []

    def note(task: str, y, preds, groups) -> None:
        r = bootstrap(y, preds, groups, a.bootstrap)
        report[task] = {"n": int(len(y)), "abnormal": int(y.sum()), **r}
        rows.append({"task": task, "n": len(y), "ill": int(y.sum()),
                     **{n: "{value:.3f} [{ci95[0]:.3f}; {ci95[1]:.3f}]".format(**r["auroc"][n]) for n in names}})
        print(rows[-1], flush=True)

    y, group, part = t.abnormal.to_numpy(), t.group.to_numpy(), t.part.to_numpy()
    for p in sorted(set(part[pn])):                                  # 1. another database
        tr, te = pn & (part != p), pn & (part == p)
        note(f"PhysioNet: held-out database {p}", y[te],
             {n: model(y[tr], group[tr]).fit(feats[n][tr], y[tr]).predict_proba(feats[n][te])[:, 1] for n in names}, group[te])
    people = {n: by_person(t[bm], feats[n][bm]) for n in names}       # 2. another hospital
    who = people[names[0]][0]
    yb, gb = who.abnormal.to_numpy(), who.group.to_numpy()
    note("trained on PhysioNet, tested on BMD-HS (people)", yb,
         {n: model(y[pn], group[pn]).fit(feats[n][pn], y[pn]).predict_proba(people[n][1])[:, 1] for n in names}, gb)
    note("trained on BMD-HS, tested on PhysioNet", y[pn],
         {n: model(yb, gb).fit(people[n][1], yb).predict_proba(feats[n][pn])[:, 1] for n in names}, group[pn])
    for task in ("abnormal", *LESIONS):                               # 3. inside BMD-HS, by people
        yy = who[task].to_numpy()
        preds = {n: np.zeros(len(yy)) for n in names}
        for seed in range(a.repeats):
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(yy, yy, gb):
                for n in names:
                    preds[n][te] += model(yy[tr], gb[tr]).fit(people[n][1][tr], yy[tr]).predict_proba(people[n][1][te])[:, 1] / a.repeats
        note(f"BMD-HS CV: {'any valve disease' if task == 'abnormal' else task}", yy, preds, gb)
    held = [report[k]["auroc"] for k in report if "held-out" in k]
    mean = {n: float(np.mean([h[n]["value"] for h in held])) for n in names}
    ext = {n: report["trained on PhysioNet, tested on BMD-HS (people)"]["auroc"][n]["value"] for n in names}
    ok = "heart" in names and min(mean["heart"], ext["heart"]) >= 0.80 and mean["heart"] > mean["simple"] and ext["heart"] > ext["simple"]
    report["decision"] = {"mean_over_databases": mean, "external_bmdhs": ext, "offered_in_the_product": bool(ok)}
    print(json.dumps(report["decision"], indent=1))
    pd.DataFrame(rows).to_csv(a.out / "valve_table.csv", index=False)
    (a.out / "valve_report.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--root", type=Path, default=Path("data"))
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--encoders", nargs="+", required=True, help="name=checkpoint; 'heart' is needed: it carries the input statistics")
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--limit", type=int, default=0, help="recordings per database (a trial run)")
    e.add_argument("--only", help="encode with this one only: two machines share the work")
    v = sub.add_parser("evaluate")
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--bootstrap", type=int, default=1000)
    v.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    extract(a) if a.command == "extract" else evaluate(a)


if __name__ == "__main__":
    main()
