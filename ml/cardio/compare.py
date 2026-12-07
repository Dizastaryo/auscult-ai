"""Table of finished runs; --best prints the run with the highest out-of-fold selection score.

  python -m cardio.compare runs/b0 runs/cnn          python -m cardio.compare --best runs/b0 runs/cnn
With several runs also tries their average (the server can hold an ensemble).
"""
import argparse
import itertools
import json
from pathlib import Path

from . import metrics
from .evaluate import oof_table


def cell(d: dict, key: str) -> str:
    lo, hi = d[key]["ci95"]
    return f"{d[key]['value']:.3f} [{lo:.3f}; {hi:.3f}]"


def blends(runs: list[Path]) -> list[tuple[float, str]]:
    """Out-of-fold score of averaging runs; logits are brought to one scale by each run's own calibration."""
    tables = {}
    for r in runs:
        t, cal = oof_table(r), json.loads((r / "metrics.json").read_text())["calibration"]
        tables[r] = t.assign(logit=cal["a"] * t.logit + cal["b"])
    out = []
    for n in range(1, len(runs) + 1):
        for combo in itertools.combinations(runs, n):
            t = metrics.ensemble_table([tables[r] for r in combo])
            out.append((metrics.selection_score(metrics.crossfit(t)), " + ".join(r.name for r in combo)))
    return sorted(out, reverse=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--best", action="store_true")
    a = p.parse_args()
    res = {r: json.loads((r / "metrics.json").read_text()) for r in a.runs}
    if a.best:
        print(max(res, key=lambda r: res[r]["selection"]))
        return
    print("| run | part | dataset | patients (ill) | AUROC | sensitivity | specificity | unclear |\n|---|---|---|---|---|---|---|---|")
    for run, m in res.items():
        for part in ("oof", "transfer", "test"):
            for name, d in m.get(part, {}).get("datasets", {}).items():
                print(f"| {run.name} | {part} | {name} | {d['patients']} ({d['ill']}) | {cell(d, 'auroc')} | {cell(d, 'sensitivity')} "
                      f"| {cell(d, 'specificity')} | {d['unclear']['value']:.2f} |")
    full = [r for r in a.runs if res[r]["folds"] == 5 and not res[r].get("transfer")]
    if len(full) > 1:
        print("\nensembles (selection score):", *[f"  {s:.4f}  {n}" for s, n in blends(full)], sep="\n")
    print()
    for run, m in res.items():
        for part in ("oof", "test"):
            d = m.get(part, {}).get("datasets", {}).get("zchsound", {}).get("defect_type")
            if d:
                print(f"{run.name} {part} defect type: top-1 {cell(d, 'top1')} (chance {d['chance']['value']:.2f}); "
                      + "; ".join(f"{k[6:]} AUROC {cell(d, k)}" for k in d if k.startswith("auroc_")))
        print(f"{run.name}: selection score {m['selection']:.4f}")
        for part in ("oof", "transfer", "test"):
            for name, d in m.get(part, {}).get("subgroups", {}).items():
                print(f"  {part:8s} {name}: AUROC {d['auroc']:.3f} ({d['ill']} ill, {d['healthy']} healthy)")


if __name__ == "__main__":
    main()
