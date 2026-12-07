"""Manifest of the adult model: HFrEF (Zenodo 16934966, CC BY 4.0), 620 people, four points, ejection fraction from echo on the same day.

  fold       "0".."4" the authors' own people-level folds; "community" the second hospital
  low        EF <= 0.40: reduced pump function. The others are patients too, not "healthy".
  irregular  from the synchronous ECG (rhythm.irregular_label)

The community set is confounded: all 5 people with low EF carry ID numbers of the main hospital, all 115 others do not. It is used for false
alarms only; an AUROC on it would measure the hospital.
  python -m cardio.adult --root data --cache
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .config import CV_FOLDS
from .rhythm import ecg_rhythm, irregular_label

LOW_EF = 0.40
SITES = ("APEX", "LLSB", "LUSB", "RUSB")


def labels(root: Path) -> dict[str, tuple[float, str]]:
    """person -> (ejection fraction, fold)"""
    files = [p for p in sorted(root.rglob("*_label.csv")) if "__MACOSX" not in p.parts and (p.stem.startswith("fold_") or p.stem == "test_set_label")]
    if len(files) != CV_FOLDS + 1:
        raise FileNotFoundError(f"expected {CV_FOLDS + 1} HFrEF label files under {root}, found {len(files)}")
    out: dict[str, tuple[float, str]] = {}
    for f in files:
        fold = "community" if f.stem == "test_set_label" else f.stem.split("_")[1]
        for line in f.read_text(encoding="utf-8-sig").split():
            key, ef = line.split(",")[:2]
            person, value = key.split("_")[0], (float(ef), fold)
            if out.setdefault(person, value) != value:
                raise ValueError(f"person {person}: two different labels or folds")
    return out


def build(root: Path) -> pd.DataFrame:
    info, rows = labels(root), []
    for wav in sorted(p for p in root.rglob("*_PCG.wav") if "__MACOSX" not in p.parts):
        person, site = wav.stem.split("_")[:2]
        ef, fold = info[person]
        hr, share = ecg_rhythm(*sf.read(wav.with_name(wav.name.replace("_PCG", "_ECG"))))
        rows.append(dict(rec_id=f"hfref/{person}_{site}", path=str(wav), patient=person, site=site, fold=fold, ef=ef, low=int(ef <= LOW_EF),
                         main_id=int(person.startswith("6001")), hr=hr, share=share))
    df = pd.DataFrame(rows)
    g = df.groupby("patient")
    df["hr_ecg"], df["irr_share"] = g.hr.transform("median"), g.share.transform("median")
    df["irregular"] = df.patient.map(g.share.apply(lambda s: irregular_label(s.to_numpy())))
    check(df)
    return df.drop(columns=["hr", "share"])


def check(df: pd.DataFrame) -> None:
    if df.rec_id.duplicated().any():
        raise ValueError("duplicate recording")
    if (df.groupby("patient")[["fold", "ef"]].nunique() > 1).any().any():
        raise ValueError("a person appears in two folds or with two labels")
    if not (df.groupby("patient").site.apply(set) == set(SITES)).all():
        raise ValueError("a person does not have all four points")


def read(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "adult_manifest.csv", dtype={"fold": str, "patient": str})


def main() -> None:
    from .train import load_signals
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--cache", action="store_true")
    a = p.parse_args()
    df = build(a.root)
    df.to_csv(a.root / "adult_manifest.csv", index=False)
    t = df.drop_duplicates("patient")
    print(t.groupby("fold").agg(people=("patient", "size"), low_ef=("low", "sum"), irregular=("irregular", lambda s: int((s == 1).sum())),
                                regular=("irregular", lambda s: int((s == 0).sum())), ef=("ef", "mean"), pulse=("hr_ecg", "median")).round(2).to_string())
    if a.cache:
        for i in np.array_split(np.arange(len(df)), 20):
            load_signals(df.iloc[i], a.root)


if __name__ == "__main__":
    main()
