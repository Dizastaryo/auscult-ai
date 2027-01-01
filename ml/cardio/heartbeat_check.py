"""Is the picture of one heartbeat (murmur.heart_cycle, the app's result screen) true? CirCor development children, one recording each,
drawn from SegNet's out-of-fold answers (the network never heard the child): the coloured part against the cardiologists' words.

Rule, written before the first run (2027-01-01):
1. a murmur is coloured on at least 80% of the recordings where the cardiologists heard one and the picture is drawn;
2. and on at most 5% of the recordings of children without a murmur (in the app the colour also needs the classifier's verdict);
3. if in more than 10% of the children with a systolic murmur only some of diastole is coloured, the colour is kept to systole.
If 1 or 2 fails, the picture is shown without the colour.

python -m cardio.heartbeat_check --out ../runs/heartbeat"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import dsp
from . import murmur as mm
from . import quality as qa
from . import segment as sg


def coloured(cycle: dict) -> dict[str, float]:
    """Share of systole and of diastole drawn as a murmur, by the app's rule (HeartCycle.part): the mean of two neighbours above 0.5."""
    n = len(cycle["curve"])
    t = (np.arange(n - 1) + 0.5) / (n - 1)
    m = np.asarray(cycle["murmur"])
    hot = (m[1:] + m[:-1]) / 2 > 0.5
    sys, dia = (t >= cycle["s1_end"]) & (t <= cycle["s2_start"]), t >= cycle["s2_end"]
    return {"systole": float(hot[sys].mean()) if sys.any() else 0.0, "diastole": float(hot[dia].mean()) if dia.any() else 0.0}


def interval(hits: int, n: int) -> list[float]:
    """Wilson's 95% interval of a share."""
    if not n:
        return [0.0, 1.0]
    z, p = 1.96, hits / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(mid - half), 3), round(float(mid + half), 3)]


def check(rec: pd.DataFrame, words: pd.DataFrame, oof: Path) -> pd.DataFrame:
    rows, nets = [], {}
    for r in rec.itertuples():
        if r.fold not in nets:
            nets[r.fold] = np.load(oof / f"fold{r.fold}" / "oof.npz")
        z = nets[r.fold][r.rec_id.replace("/", "__")].astype(np.float32)
        x, post, mur = dsp.load(r.wav), z[:, :-1], z[:, -1]
        states = sg.decode(post, min_cycle=sg.MIN_CYCLE)
        clear = qa.judge(qa.measure(x, post, states)["consistency"]) == "good"
        c = mm.heart_cycle(x, states, mur) if clear else None
        w = words.loc[int(r.patient.split("/")[1])]
        rows.append({"rec": r.rec_id, "fold": r.fold, "murmur": r.kind, "drawn": c is not None, "systolic": isinstance(w["Systolic murmur timing"], str),
                     "diastolic": isinstance(w["Diastolic murmur timing"], str), "timing": w["Systolic murmur timing"],
                     "grade": w["Systolic murmur grading"], **(coloured(c) if c else {"systole": np.nan, "diastole": np.nan})})
    return pd.DataFrame(rows)


def report(t: pd.DataFrame) -> dict:
    d = t[t.drawn]
    hot, ill = (d.systole > 0) | (d.diastole > 0), d.murmur
    share = lambda mask, of: {"n": int(of.sum()), "share": round(float(mask[of].mean()), 3) if of.any() else None,
                              "ci": interval(int(mask[of].sum()), int(of.sum()))}
    return {"drawn": {k: share(t.drawn, t.murmur == v) for k, v in (("murmur", True), ("none", False))},
            "1_murmur_coloured": share(hot, ill), "2_no_murmur_coloured": share(hot, ~ill),
            "3_systolic_only_but_diastole_coloured": share(d.diastole > 0, ill & hot & d.systolic & ~d.diastolic),
            "coloured_by_grade": {str(g): share(hot, ill & (d.grade == g)) for g in sorted(d.grade[ill].dropna().unique())}}


def main(a) -> dict:
    from .segment_net import circor_folder, circor_patients, recordings
    rec = recordings(a.root).sample(frac=1, random_state=0)
    ill = rec[rec.murmur.astype(str) == "1"].drop_duplicates("patient").assign(kind=True)
    well = rec[rec.patient_murmur.astype(str) == "0"].drop_duplicates("patient").head(a.well).assign(kind=False)
    t = check(pd.concat([ill, well]).iloc[a.part[0]::a.part[1]], circor_patients(circor_folder(a.root)), a.oof)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / f"part{a.part[0]}.csv", index=False)
    parts = [pd.read_csv(f) for f in sorted(a.out.glob("part*.csv"))]
    out = report(pd.concat(parts))
    (a.out / "report.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("../data"))
    ap.add_argument("--oof", type=Path, default=Path("../runs/segnet_run/segnet"))
    ap.add_argument("--well", type=int, default=150)
    ap.add_argument("--part", type=int, nargs=2, default=[0, 1], help="k n: every n-th recording from the k-th; the report joins the parts that are there")
    ap.add_argument("--out", type=Path, default=Path("../runs/heartbeat"))
    print(json.dumps(main(ap.parse_args()), indent=1))
