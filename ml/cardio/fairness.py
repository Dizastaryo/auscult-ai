"""Is the children's model equally good for everyone it serves? AUROC and the conformal guarantee (alpha 0.05, audible disease) by age
group and by sex, out of fold; the same on the locked test as a secondary check. A model good on average can fail infants or girls; a
guarantee kept overall can be broken inside a group: both are measured, not assumed.

    python -m cardio.fairness --root data --run runs/students/children_student
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import conformal as cf

AGE_GROUPS = ("infant (3-12 months)", "child (1-12 years)", "adolescent (12-18 years)")


def demographics(root: Path) -> pd.DataFrame:
    """patient -> age group and sex, from CirCor's table (categories) and ZCHSound's (age in days)."""
    rows = []
    c = pd.read_csv(next(root.rglob("training_data.csv")))
    age = {"Neonate": AGE_GROUPS[0], "Infant": AGE_GROUPS[0], "Child": AGE_GROUPS[1], "Adolescent": AGE_GROUPS[2]}
    for r in c.itertuples():
        rows.append({"patient": f"circor/{r[1]}", "age_group": age.get(r.Age), "sex": {"Female": "female", "Male": "male"}.get(r.Sex)})
    for f in root.rglob("*Heartsound Data Details.csv"):
        if "__MACOSX" in f.parts:
            continue                                       # resource forks of a Mac archive, not tables
        z = pd.read_csv(f)
        age_col = next((c for c in z.columns if c.lower().startswith("age")), None)
        if age_col is None or "fileName" not in z.columns:
            continue
        for r in z.to_dict("records"):
            days = r[age_col]
            g = AGE_GROUPS[0] if days < 365 else AGE_GROUPS[1] if days < 12 * 365 else AGE_GROUPS[2]
            rows.append({"patient": f"zch/{str(r['fileName']).removesuffix('.wav')}", "age_group": g,
                         "sex": {"F": "female", "M": "male"}.get(str(r["gender"]).strip())})
    return pd.DataFrame(rows).drop_duplicates("patient").set_index("patient")


def auroc_ci(y, s, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return None, [None, None]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(roc_auc_score(y[i], s[i]))
    return float(roc_auc_score(y, s)), [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def by_group(t: pd.DataFrame, answers: np.ndarray, column: str) -> dict:
    out = {}
    for g, d in t.groupby(column):
        m = (t[column] == g).to_numpy()
        a, ci = auroc_ci(d.y.to_numpy(), d.score.to_numpy())
        j = cf.judge(d.score.to_numpy(), d.y.to_numpy(), answers[m])
        out[str(g)] = {"n": int(len(d)), "ill": int(d.y.sum()), "auroc": a, "auroc_ci95": ci,
                       "missed_ill": j["missed_ill"], "false_alarm": j["false_alarm"], "unclear": j["unclear"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--run", type=Path, default=Path("runs/students/children_student"))
    ap.add_argument("--out", type=Path, default=Path("runs/fairness"))
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    demo = demographics(a.root)
    t = cf.children(a.run)
    t = t[~t.silent].join(demo, on="patient")
    answers = cf.cross_answers(t, a.alpha)
    report = {"out_of_fold": {"age": by_group(t, answers, "age_group"), "sex": by_group(t, answers, "sex")}}
    test_file = a.run / "pred_test.csv"
    if test_file.exists():
        cal = t
        test = pd.read_csv(test_file, dtype={"fold": str}, keep_default_na=False)
        silent = (test.dataset == "circor") & (test.pathology == 1) & (test.patient_murmur != 1)
        test = test[~silent].join(demo, on="patient")
        tt = pd.DataFrame({"patient": test.patient, "score": test.logit, "y": test.pathology.astype(int), "age_group": test.age_group,
                           "sex": test.sex, "dataset": test.dataset})
        th = cf.thresholds(cal.score.to_numpy(), cal.y.to_numpy(), a.alpha)
        ans = cf.answer(tt.score.to_numpy(), th)
        report["locked_test"] = {"age": by_group(tt, ans, "age_group"), "sex": by_group(tt, ans, "sex")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    for part, groups in report.items():
        for kind, gs in groups.items():
            for g, v in gs.items():
                au = f"{v['auroc']:.3f} [{v['auroc_ci95'][0]:.3f}; {v['auroc_ci95'][1]:.3f}]" if v["auroc"] is not None else "—"
                print(f"{part:12s} {kind:4s} {g:26s} n {v['n']:4d} ill {v['ill']:3d}  AUROC {au}  missed {v['missed_ill']:.3f} "
                      f"false alarm {v['false_alarm']:.3f} unclear {v['unclear']:.3f}")


if __name__ == "__main__":
    main()
