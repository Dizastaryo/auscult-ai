"""Is the model useful, not only accurate? Two questions a clinician asks of a screening tool.

1. Decision curve analysis (Vickers & Elkin, Med Decis Making 2006): the net benefit of acting on the model at a threshold probability pt,
       NB(pt) = TP/N - FP/N * pt / (1 - pt),
   against "refer everyone" and "refer no one". pt is how many false referrals a doctor accepts for one found patient (pt = 0.1: up to
   nine). A useful model lies above both lines over the thresholds that make sense.
2. What an alarm means where the app will be used: in the datasets a third of the children are ill, in a population about 1%. Positive
   and negative predictive values at a prevalence p follow from sensitivity and specificity (Bayes):
       PPV = sens p / (sens p + (1 - spec)(1 - p)),   NPV = spec (1 - p) / (spec (1 - p) + (1 - sens) p).

    python -m cardio.utility
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import conformal as cf


def net_benefit(p: np.ndarray, y: np.ndarray, pt: float) -> float:
    act = p >= pt
    n = len(y)
    return float((act & (y == 1)).sum() / n - (act & (y == 0)).sum() / n * pt / (1 - pt))


def curve(p: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    prev = float(y.mean())
    return [{"pt": float(t), "model": net_benefit(p, y, t), "refer_all": prev - (1 - prev) * t / (1 - t), "refer_none": 0.0}
            for t in thresholds]


def predictive(sens: float, spec: float, prevalence: float) -> dict:
    ppv = sens * prevalence / (sens * prevalence + (1 - spec) * (1 - prevalence))
    npv = spec * (1 - prevalence) / (spec * (1 - prevalence) + (1 - sens) * prevalence)
    return {"prevalence": prevalence, "ppv": ppv, "npv": npv, "alarms_per_1000": 1000 * (sens * prevalence + (1 - spec) * (1 - prevalence)),
            "ill_found_per_1000": 1000 * sens * prevalence, "ill_missed_per_1000": 1000 * (1 - sens) * prevalence}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/students"))
    ap.add_argument("--children-run", type=Path, help="the served children's run, when it is not <runs>/children_student")
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--out", type=Path, default=Path("runs/utility"))
    a = ap.parse_args()
    report = {}
    kids = cf.children(a.children_run or a.runs / "children_student")
    kids = kids[~kids.silent]
    cal = json.loads((a.models / "children/children_student/metrics.json").read_text())["calibration"]
    p_kids = expit(cal["a"] * kids.score.to_numpy() + cal["b"])
    y_kids = kids.y.to_numpy()
    grid = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    report["children"] = {"decision_curve": curve(p_kids, y_kids, grid)}
    # the conformal answer: "signs" -> refer; "unclear" -> also a doctor (the safety floor); "no signs" -> not now
    g = json.loads((a.models / "children/children_student/conformal.json").read_text())
    refer = p_kids > g["none_until"]                      # signs, as the server says it
    refer_or_unclear = p_kids >= g["signs_from"]          # signs or unclear: both lead to a doctor
    for name, act in (("signs", refer), ("signs_or_unclear", refer_or_unclear)):
        sens = float(act[y_kids == 1].mean())
        spec = float((~act)[y_kids == 0].mean())
        report["children"][name] = {"sensitivity": sens, "specificity": spec,
                                    "at_prevalence": [predictive(sens, spec, p) for p in (0.01, 0.05, 0.1)]}
    adults = pd.read_csv(a.runs / "adults_student/oof_scored.csv")
    from .adult_eval import score
    head = json.loads((a.models / "adults/pump/adults_student/metrics.json").read_text())["head"]
    p_ad, y_ad = np.asarray(score(adults, head)), adults.low.to_numpy().astype(int)
    report["adults"] = {"decision_curve": curve(p_ad, y_ad, grid)}
    ga = json.loads((a.models / "adults/pump/adults_student/conformal.json").read_text())
    for name, act in (("signs", p_ad > ga["none_until"]), ("signs_or_unclear", p_ad >= ga["signs_from"])):
        sens = float(act[y_ad == 1].mean())
        spec = float((~act)[y_ad == 0].mean())
        report["adults"][name] = {"sensitivity": sens, "specificity": spec,
                                  "at_prevalence": [predictive(sens, spec, p) for p in (0.01, 0.03, 0.1)]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    for who, r in report.items():
        print(f"== {who}")
        for c in r["decision_curve"]:
            print(f"   pt {c['pt']:.2f}: net benefit model {c['model']:+.3f} | refer all {c['refer_all']:+.3f} | none 0")
        for name in ("signs", "signs_or_unclear"):
            v = r[name]
            print(f"   {name}: sens {v['sensitivity']:.3f} spec {v['specificity']:.3f}")
            for q in v["at_prevalence"]:
                print(f"      prevalence {q['prevalence']:.0%}: PPV {q['ppv']:.3f} NPV {q['npv']:.4f}  per 1000 checked: "
                      f"{q['alarms_per_1000']:.0f} referred, {q['ill_found_per_1000']:.1f} ill found, {q['ill_missed_per_1000']:.2f} missed")


if __name__ == "__main__":
    main()
