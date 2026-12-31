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


# ---------- the second test: data no network of ours ever saw (ml/docs/adult_valve.md, written before it ran)

def jordan(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(recordings, people) of Fraiwan et al. 2025. The class folders are per point, not per person: the truth is the echo grade in the
    table. ill: the largest grade is 2 or 3; heard: the doctor's stethoscope found something at any point."""
    import re
    x = next(folder.rglob("*.xlsx"))
    t = pd.read_excel(x).iloc[:, :9]
    t.columns = ["id", "age", "sex", "site", "steth", "steth_note", "echo", "grade", "note"]
    t = t[t.site.notna()].copy()
    t[["id", "age", "sex"]] = t[["id", "age", "sex"]].ffill()
    t["grade"] = pd.to_numeric(t.grade, errors="coerce")
    word = lambda c: t[c].fillna("N").astype(str).str.strip().str.upper()
    t["steth"], t["echo"] = word("steth"), word("echo")
    who = t.groupby("id").agg(age=("age", "first"), sex=("sex", "first"), grade=("grade", "max"), heard=("steth", lambda v: int((v != "N").any())),
                              prosthesis=("echo", lambda v: int((v == "ME").any())),
                              lesions=("echo", lambda v: "+".join(sorted(set(v) - {"N"})))).reset_index()
    who["patient"], who["ill"] = "jordan/" + who.id.astype(int).astype(str), (who.grade >= 2).astype(int)
    rows = []
    for w in sorted(folder.rglob("*.wav")):
        m = re.match(r"E_H_(\d+)_(\w)", w.stem)
        rows.append({"rec_id": f"jordan/{w.stem}", "path": str(w), "patient": f"jordan/{m[1]}", "site": m[2]})
    rec = pd.DataFrame(rows).drop_duplicates("rec_id")
    return rec, who[who.patient.isin(rec.patient)].reset_index(drop=True)      # four people of the table have no recordings (none is ill)


def young(folder: Path) -> pd.DataFrame:
    """HSBP-DB: volunteers of 22.7 +- 2.0 years. RT050R3S100D065B076: at rest (EX: after exercise), person 50, session 3, 100/65, 76."""
    import re
    rows = []
    for w in sorted(folder.rglob("*.wav")):
        m = re.fullmatch(r"(RT|EX)(\d+)R(\d)S(\d+)D(\d+)B(\d+)", w.stem)
        if m is None:
            raise ValueError(f"unexpected file name: {w.name}")
        rows.append({"rec_id": f"young/{w.stem}", "path": str(w), "patient": f"young/{m[2]}", "rest": int(m[1] == "RT"), "session": int(m[3]),
                     "systolic": int(m[4]), "diastolic": int(m[5]), "b": int(m[6])})
    return pd.DataFrame(rows)


def lodo_threshold(m, x: np.ndarray, t: pd.DataFrame, specificity: float = 0.90) -> float:
    """The alarm threshold: every database scored by a model of the others; its healthy recordings below it with this probability."""
    from sklearn.base import clone
    y, z = t.abnormal.to_numpy(), np.zeros(len(t))
    for p in t.part.unique():
        te = (t.part == p).to_numpy()
        z[te] = clone(m).fit(x[~te], y[~te]).decision_function(x[te])
    return float(np.quantile(z[y == 0], specificity))


def external(a) -> None:
    from sklearn.metrics import roc_auc_score
    from . import dsp
    from .foundation import Views
    from .model import M2D
    from .probe import bootstrap, weights_file
    a.out.mkdir(parents=True, exist_ok=True)
    rec, who = jordan(a.jordan)
    kids = young(a.young)
    print("Jordan:", len(rec), "recordings,", len(who), "people, ill", who.ill.sum(), "| young:", len(kids), "recordings,", kids.patient.nunique(),
          "people, at rest", kids.rest.sum(), "| names", kids.rec_id.head(3).tolist(), flush=True)
    new = pd.concat([rec.assign(rest=1), kids], ignore_index=True)
    signals = [dsp.load(p) for p in new.path]
    named = {s.split("=", 1)[0]: weights_file(Path(s.split("=", 1)[1])) for s in a.encoders}
    heart = torch.load(named["heart"], map_location="cpu", weights_only=True)
    views = Views(heart["view_mean"], heart["view_std"])
    feats = {"simple": np.stack([simple(s) for s in signals])}
    for n, w in named.items():
        feats[n] = encode(M2D(3, 12, w).eval(), views, signals)
        np.save(a.out / f"external_{n}.npy", feats[n])
    new.drop(columns="path").to_csv(a.out / "external_recordings.csv", index=False)
    t = pd.read_csv(a.train / "recordings.csv")
    y, group = t.abnormal.to_numpy(), t.group.to_numpy()
    ok = who[who.prosthesis == 0].sort_values("patient").reset_index(drop=True)
    yy = ok.ill.to_numpy()
    report, preds, scores = {}, {}, new[["rec_id", "patient", "rest"]].copy()
    by = lambda z, rows: pd.Series(z[rows], index=new.patient[rows]).groupby(level=0).mean()
    isj, isy = new.rec_id.str.startswith("jordan/").to_numpy(), (new.rec_id.str.startswith("young/") & (new.rest == 1)).to_numpy()
    if not isy.any():
        isy = new.rec_id.str.startswith("young/").to_numpy()
    for n, x in feats.items():
        xt = np.load(a.train / f"features_{n}.npy")
        m = model(y, group).fit(xt, y).best_estimator_
        z = m.decision_function(x)
        thr = lodo_threshold(m, xt, t)
        person, fresh = by(z, isj).reindex(ok.patient), by(z, isy)
        preds[n], scores[n] = person.to_numpy(), z
        sent = person.to_numpy() >= thr
        report[n] = {"threshold": thr, "sensitivity": float(sent[yy == 1].mean()), "specificity": float((~sent)[yy == 0].mean()),
                     "young_alarms": float((fresh >= thr).mean()), "young_people": int(len(fresh))}
        for part, sel in (("PhysioNet only", (t.set == "physionet2016").to_numpy()), ("BMD-HS only", (t.set == "bmdhs").to_numpy())):
            q = model(y[sel], group[sel]).fit(xt[sel], y[sel])
            report[n][f"AUROC, trained on {part}"] = float(roc_auc_score(yy, by(q.decision_function(x), isj).reindex(ok.patient)))
    preds["age"] = ok.age.to_numpy(float)
    boot = bootstrap(yy, preds, ok.patient.to_numpy(), a.bootstrap)
    h = preds["heart"]
    for k in ("MR", "TR", "AR"):                                   # which valve: the ill with this lesion against all who are not ill
        sel = (yy == 0) | ok.lesions.str.contains(k).to_numpy()
        report["heart"][f"AUROC, ill with {k}"] = [float(roc_auc_score(yy[sel], h[sel])), int(yy[sel].sum())]
    alarms = int(ok.heard.sum())                                    # as many people sent as the doctor sent
    top = np.argsort(-h)[:alarms]
    report["doctor"] = {"found": int(ok.heard[yy == 1].sum()), "ill": int(yy.sum()), "false": int(ok.heard[yy == 0].sum()), "others": int((yy == 0).sum())}
    report["heart_at_the_doctors_number_of_alarms"] = {"alarms": alarms, "found": int(yy[top].sum())}
    a_, lo = boot["auroc"]["heart"]["value"], boot["auroc"]["heart"]["ci95"][0]
    checks = {"auroc >= 0.80": a_ >= 0.80, "lower bound >= 0.70": lo >= 0.70, "better than simple": a_ > boot["auroc"]["simple"]["value"],
              "young alarms <= 10%": report["heart"]["young_alarms"] <= 0.10}
    report.update(bootstrap=boot, checks={k: bool(v) for k, v in checks.items()}, offered_in_the_product=bool(all(checks.values())))
    scores.to_csv(a.out / "external_scores.csv", index=False)
    ok.to_csv(a.out / "external_people.csv", index=False)
    (a.out / "external_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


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
    x = sub.add_parser("external")
    x.add_argument("--jordan", type=Path, required=True)
    x.add_argument("--young", type=Path, required=True)
    x.add_argument("--train", type=Path, required=True, help="the folder of extract: recordings.csv and features_*.npy")
    x.add_argument("--encoders", nargs="+", required=True)
    x.add_argument("--out", type=Path, required=True)
    x.add_argument("--bootstrap", type=int, default=2000)
    a = p.parse_args()
    {"extract": extract, "evaluate": evaluate, "external": external}[a.command](a)


if __name__ == "__main__":
    main()
