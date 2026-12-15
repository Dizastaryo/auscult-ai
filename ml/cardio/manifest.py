"""Recording-level manifest of the children model and person-level splits.

Every rule below follows from measurements of the actual recordings (ml/docs/data_analysis.md), not from dataset descriptions.

  pathology 1 / 0      murmur 0 / 1 / 2 / -1 (CirCor only)      type index in TYPES or -1 (ZCHSound only)
  weight    how much the diagnosis teaches: 0 = the disease cannot be heard, evaluation only
  patient   what is diagnosed (a bag of recordings)   group  a person (never split between folds)
  stratum   cell inside which healthy and ill are drawn equally often
  fold      "test" locked (CirCor, ZCHSound) | "0".."4" cross-validation
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
import soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold

from .config import (ABSENT, CV_FOLDS, DATASETS, IGNORE, INNOCENT_WEIGHT, MIN_AGE_DAYS, PRESENT, SILENT_WEIGHT, SPLIT_SEED,
                     TEST_FRACTION_FOLDS, TYPES, UNKNOWN)

MURMUR_CODE = {"Absent": ABSENT, "Present": PRESENT, "Unknown": UNKNOWN}
AGE_BINS = ((365, "0-1y"), (1095, "1-3y"), (10 ** 6, "3y+"))
COLUMNS = ["rec_id", "path", "dataset", "source", "patient", "group", "location", "diagnosis", "murmur", "patient_murmur", "pathology",
           "type", "weight", "stratum", "fold"]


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


def locate(root: Path, name: str) -> Path:
    hits = sorted(p for p in root.rglob(name) if "__MACOSX" not in p.parts)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def row(rec_id, path, dataset, source, patient, group=None, location="", diagnosis="", murmur=IGNORE, patient_murmur=IGNORE, pathology=0,
        defect=IGNORE, weight=1.0, stratum=None, fold="") -> dict:
    return dict(rec_id=rec_id, path=str(path), dataset=dataset, source=source, patient=patient, group=group or patient, location=location,
                diagnosis=diagnosis, murmur=murmur, patient_murmur=patient_murmur, pathology=pathology, type=defect, weight=weight,
                stratum=stratum or source, fold=fold)


def circor(root: Path) -> list[dict]:
    """70 people appear under two patient IDs (one per campaign, linked by "Additional ID"). Pregnant women and newborns are left out."""
    csv = locate(root, "training_data.csv")
    meta = pd.read_csv(csv, dtype=str, keep_default_na=False).replace("nan", "")
    meta["Additional ID"] = meta["Additional ID"].str.replace(r"\.0$", "", regex=True)
    groups = person_groups(meta["Patient ID"].tolist(), meta["Additional ID"].tolist())
    rows = []
    for m in meta.to_dict("records"):
        if m["Pregnancy status"] == "True" or m["Age"] == "Neonate":
            continue
        pid, heard, label = m["Patient ID"], set(m["Murmur locations"].split("+")) - {""}, MURMUR_CODE[m["Murmur"]]
        ill = int(m["Outcome"] == "Abnormal")
        weight = SILENT_WEIGHT if ill and label != PRESENT else INNOCENT_WEIGHT if not ill and label == PRESENT else 1.0
        for wav in sorted((csv.parent / "training_data").glob(f"{pid}_*.wav")):
            loc, here = wav.stem.split("_")[1], label
            if label == PRESENT and heard and loc not in heard:
                here = ABSENT  # annotator heard the murmur, but not at this point
            rows.append(row(f"circor/{wav.stem}", wav, "circor", m["Campaign"], f"circor/{pid}", f"circor/{groups[pid]}", loc, m["Murmur"],
                            here, label, ill, weight=weight))
    return rows


def zchsound(root: Path) -> list[dict]:
    """Ill children are younger (median 1 year against 3.3), and heart rate alone separates them at AUROC 0.69, so classes are balanced inside
    age bins. Left out: newborns of 0-6 days (no audible signal beyond recording conditions) and PFO (a normal finding in infants)."""
    clean = locate(root, "Clean Heartsound Data Details.csv")
    files = {p.stem: p for p in clean.parent.rglob("*.wav") if "__MACOSX" not in p.parts}
    rows = []
    for m in pd.read_csv(clean, encoding="utf-8-sig").to_dict("records"):
        stem, diag = m["fileName"].strip().removesuffix(".wav"), m["diagnosis"].strip()
        if diag == "PFO" or m["age(days)"] < MIN_AGE_DAYS:
            continue
        age = next(name for limit, name in AGE_BINS if m["age(days)"] < limit)
        rows.append(row(f"zch/{stem}", files[stem], "zchsound", "zch_clean", f"zch/{stem}", diagnosis=diag,
                        pathology=int(diag != "NORMAL"), defect=TYPES.index(diag) if diag in TYPES else IGNORE, stratum=f"zch_{age}"))
    return rows


def drop_copies(df: pd.DataFrame) -> pd.DataFrame:
    """Identical audio under different names: 6 pairs of "different" children in ZCHSound."""
    check = df.rec_id.str.startswith("zch/")
    pcm = df.path[check].map(lambda p: hashlib.sha1(sf.read(p, dtype="int16")[0].tobytes()).hexdigest())
    return df.drop(index=pcm.index[pcm.duplicated()]).reset_index(drop=True)


def assign_folds(df: pd.DataFrame, label: pd.Series) -> pd.Series:
    """Locked test people + CV folds over the others, stratified by a person-level label."""
    people = label.groupby(df.group).max().sort_index()

    def split(sub: pd.Series, n: int, seed: int):
        return StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(sub, sub, sub.index)

    fold = pd.Series("", index=people.index, dtype=object)
    dev_idx, test_idx = next(split(people, TEST_FRACTION_FOLDS, SPLIT_SEED))
    fold.iloc[test_idx] = "test"
    dev = people.iloc[dev_idx]
    for k, (_, val) in enumerate(split(dev, CV_FOLDS, SPLIT_SEED + 1)):
        fold[dev.index[val]] = str(k)
    return df.group.map(fold)


FROZEN = Path(__file__).with_name("splits") / "children.csv"


def build(root: Path) -> pd.DataFrame:
    """Folds come from the frozen split (cardio/splits/children.csv: group -> fold), never recomputed: StratifiedGroupKFold shuffles
    differently in other scikit-learn versions, and a recomputed split would quietly move children into and out of the locked test."""
    df = pd.DataFrame(circor(root) + zchsound(root), columns=COLUMNS)
    df = drop_copies(df)
    if FROZEN.exists():
        frozen = pd.read_csv(FROZEN, dtype={"fold": str}, keep_default_na=False).set_index("group").fold
        missing = sorted(set(df.group) - set(frozen.index))
        if missing:
            raise ValueError(f"{len(missing)} groups are not in the frozen split, e.g. {missing[:3]}: the data changed")
        df["fold"] = df.group.map(frozen)
    else:
        for name, label in (("circor", df.patient_murmur * 2 + df.pathology), ("zchsound", (df.diagnosis + df.stratum).astype("category").cat.codes)):
            k = df.dataset == name
            df.loc[k, "fold"] = assign_folds(df[k], label[k])
    check(df)
    return df


def check(df: pd.DataFrame) -> None:
    if df.rec_id.duplicated().any():
        raise ValueError("duplicate rec_id")
    if (df.groupby("group").fold.nunique() > 1).any():
        raise ValueError("a person appears in more than one fold")
    if not df.fold.isin(["test", *map(str, range(CV_FOLDS))]).all():
        raise ValueError("recording without a fold")
    if (df.groupby("patient").pathology.nunique() > 1).any():
        raise ValueError("a patient has two diagnoses")
    if not df.pathology.isin([0, 1]).all():
        raise ValueError("recording without a diagnosis")
    if set(df.dataset) != set(DATASETS):
        raise ValueError("a dataset is missing or unknown")


def main() -> None:
    from .train import load_signals
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--cache", action="store_true", help="also preprocess all audio (needed once before training)")
    a = p.parse_args()
    df = build(a.root)
    df.to_csv(a.root / "manifest.csv", index=False)
    print(df.groupby(["dataset", "fold"]).agg(recs=("rec_id", "size"), patients=("patient", "nunique"), people=("group", "nunique"),
                                              ill=("pathology", "mean")).round(3).to_string())
    if a.cache:
        load_signals(df, a.root)


if __name__ == "__main__":
    main()
