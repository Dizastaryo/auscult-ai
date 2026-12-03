"""Unified recording-level manifest and person-level splits.

Columns: rec_id, path, dataset, source, patient, group, location, murmur, patient_murmur, abnormal, fold
  group  - a *person*. CirCor lists some people twice (one ID per campaign, linked by "Additional ID"),
           so splitting on Patient ID alone would leak people between train and test.
  fold   - "test" or 0..CV_FOLDS-1 for CirCor, "external" otherwise.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import ABSENT, CV_FOLDS, IGNORE, PRESENT, SPLIT_SEED, TEST_FRACTION_FOLDS, UNKNOWN

MURMUR_CODE = {"Absent": ABSENT, "Present": PRESENT, "Unknown": UNKNOWN}


def person_groups(ids: list[str], linked: list[str]) -> dict[str, str]:
    """Union-find over (patient, additional id) links."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, other in zip(ids, linked):
        a = find(i)
        if other:
            b = find(other)
            parent[max(a, b)] = min(a, b)
    return {i: find(i) for i in ids}


def circor(root: Path) -> pd.DataFrame:
    csv = next(root.rglob("training_data.csv"))
    wav_dir = csv.parent / "training_data"
    # IDs must stay strings; the literal "nan" means missing in this file
    meta = pd.read_csv(csv, dtype=str, keep_default_na=False).replace("nan", "")
    meta["Additional ID"] = meta["Additional ID"].str.replace(r"\.0$", "", regex=True)
    groups = person_groups(meta["Patient ID"].tolist(), meta["Additional ID"].tolist())
    rows = []
    for m in meta.to_dict("records"):
        pid = m["Patient ID"]
        heard = set(m["Murmur locations"].split("+")) - {""}
        patient_label = MURMUR_CODE[m["Murmur"]]
        for wav in sorted(wav_dir.glob(f"{pid}_*.wav")):
            loc = wav.stem.split("_")[1]
            label = patient_label
            if label == PRESENT and heard and loc not in heard:
                label = ABSENT  # annotator heard the murmur, but not at this point
            rows.append(dict(rec_id=f"circor/{wav.stem}", path=str(wav), dataset="circor", source=m["Campaign"],
                             patient=f"circor/{pid}", group=f"circor/{groups[pid]}", location=loc, murmur=label,
                             patient_murmur=patient_label, abnormal=int(m["Outcome"] == "Abnormal")))
    return pd.DataFrame(rows)


def physionet2016(root: Path) -> pd.DataFrame:
    """Subject IDs are missing for most records, hence external test only: never split this dataset."""
    rows = []
    for ref in sorted(root.glob("training-*/REFERENCE.csv")):
        for rec, label in pd.read_csv(ref, header=None).itertuples(index=False):
            rid = f"p2016/{rec}"
            rows.append(dict(rec_id=rid, path=str(ref.parent / f"{rec}.wav"), dataset="physionet2016", source=ref.parent.name,
                             patient=rid, group=rid, location="", murmur=IGNORE, patient_murmur=IGNORE, abnormal=int(label == 1)))
    return pd.DataFrame(rows)


def bmdhs(root: Path) -> pd.DataFrame:
    """CC BY-NC-ND 4.0: evaluation only, must not contribute to shipped weights."""
    csv = next(root.rglob("train.csv"))
    rows = []
    for m in pd.read_csv(csv, dtype=str, keep_default_na=False, encoding="utf-8-sig").to_dict("records"):
        if m["N"] not in ("0", "1"):
            continue  # one patient (mitral valve prolapse) has no label
        for i in range(1, 9):
            name = m[f"recording_{i}"]
            wav = csv.parent / "train" / f"{name}.wav"
            if name and wav.exists():
                rows.append(dict(rec_id=f"bmdhs/{name}", path=str(wav), dataset="bmdhs", source="bmdhs",
                                 patient=f"bmdhs/{m['patient_id']}", group=f"bmdhs/{m['patient_id']}", location=name.split("_")[-1],
                                 murmur=IGNORE, patient_murmur=IGNORE, abnormal=int(m["N"] == "0")))
    return pd.DataFrame(rows)


def assign_folds(df: pd.DataFrame) -> pd.Series:
    """Locked test set + CV folds over people, stratified by murmur x outcome."""
    people = df.groupby("group").agg(murmur=("patient_murmur", "max"), abnormal=("abnormal", "max")).sort_index()
    strata = people.murmur * 2 + people.abnormal

    def split(sub: pd.DataFrame, n: int, seed: int):
        return StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(sub, strata[sub.index], sub.index)

    fold = pd.Series("", index=people.index, dtype=object)
    dev_idx, test_idx = next(split(people, TEST_FRACTION_FOLDS, SPLIT_SEED))
    fold.iloc[test_idx] = "test"
    dev = people.iloc[dev_idx]
    for k, (_, val) in enumerate(split(dev, CV_FOLDS, SPLIT_SEED + 1)):
        fold[dev.index[val]] = str(k)
    return df.group.map(fold)


def build(root: Path) -> pd.DataFrame:
    df = circor(root / "circor")
    df["fold"] = assign_folds(df)
    parts = [df]
    for name, loader in (("physionet2016", physionet2016), ("bmdhs", bmdhs)):
        if (root / name / ".complete").exists():
            parts.append(loader(root / name).assign(fold="external"))
    out = pd.concat(parts, ignore_index=True)
    check(out)
    return out


def check(df: pd.DataFrame) -> None:
    if df.rec_id.duplicated().any():
        raise ValueError("duplicate rec_id")
    if (df.groupby("group").fold.nunique() > 1).any():
        raise ValueError("a person appears in more than one fold")
    if (df.fold == "").any() or df.fold.isna().any():
        raise ValueError("recording without a fold")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    a = p.parse_args()
    df = build(a.root)
    df.to_csv(a.root / "manifest.csv", index=False)
    print(df.groupby(["dataset", "fold"]).agg(recs=("rec_id", "size"), patients=("patient", "nunique"), people=("group", "nunique"),
                                              abnormal=("abnormal", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
