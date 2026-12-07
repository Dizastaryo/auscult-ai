"""Which defect? A simple classifier on frozen M2D features, next to the type head of the trained network.

With about 20 children for the rarest defect a regularised linear model overfits less than a fine-tuned network, so both are measured on the
same folds and the better one is used. The features come from M2D as it was pretrained (no heart sounds), never from a network that has been
fine-tuned on the training children: their features would be memorised and the linear model would learn from too clean examples.

  python -m cardio.types --root data --run runs/m2d
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import dsp, metrics
from .config import IGNORE, TYPES
from .evaluate import oof_table
from .model import HeartNet
from .train import load_signals, read_manifest

MIN_AUROC_LOW = 0.7     # decided before training: a defect is named only if the lower end of its 95% interval reaches this


@torch.no_grad()
def embed(model: HeartNet, signals: dict[str, np.ndarray], ids: list[str], device, batch: int = 64) -> np.ndarray:
    """Mean over time of every frequency row of the encoder, averaged over the windows of a recording."""
    model.eval()
    out = []
    for r in ids:
        x = torch.from_numpy(dsp.windows(signals[r]))
        parts = [model.backbone(model.norm(model.frontend(x[i:i + batch].to(device)))).mean(dim=3).flatten(1) for i in range(0, len(x), batch)]
        out.append(torch.cat(parts).mean(0).float().cpu().numpy())
    return np.stack(out)


def make_probe(shape: tuple[int, int], smallest: int):
    """The strength is chosen by an inner cross-validation of the whole chain, so scaling and projection never see the inner validation part.
    With fewer than 8 children of some defect an inner split is meaningless and a strong fixed regularisation is used."""
    chain = make_pipeline(StandardScaler(), PCA(min(32, shape[0] // 2, shape[1]), random_state=0),
                          LogisticRegression(C=0.03, class_weight="balanced", max_iter=2000))
    if smallest < 8:
        return chain
    inner = StratifiedKFold(4, shuffle=True, random_state=0)
    return GridSearchCV(chain, {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}, cv=inner, scoring="balanced_accuracy")


def probe_oof(x: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Every child is judged by a classifier whose scaling, projection, strength and weights were fitted without this child's fold."""
    p = np.zeros((len(y), len(TYPES)))
    for k in np.unique(fold):
        tr = fold != k
        seen, counts = np.unique(y[tr], return_counts=True)
        if len(seen) < 2:
            raise ValueError(f"fold {k}: the other folds contain only one defect")
        m = make_probe(x[tr].shape, counts.min()).fit(x[tr], y[tr])
        p[np.ix_(~tr, m.classes_)] = m.predict_proba(x[~tr])      # a defect absent from the other folds keeps probability 0
    return p


def macro(report: dict) -> float:
    return float(np.mean([report[f"auroc_{t}"] for t in TYPES]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--run", type=Path, required=True, help="trained run whose type head is compared")
    p.add_argument("--backbone", default="m2d")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = read_manifest(a.root)
    df = df[(df.type != IGNORE) & (df.fold != "test")].reset_index(drop=True)       # locked children stay locked
    net = oof_table(a.run)
    df = df[df.patient.isin(net.index)].reset_index(drop=True)
    model = HeartNet(a.backbone, pretrained=not a.no_pretrained).to(device)
    x = embed(model, load_signals(df, a.root), df.rec_id.tolist(), device)          # ZCHSound: one recording per child
    columns = [f"p_{t}" for t in TYPES]
    head = net.loc[df.patient, columns].to_numpy()
    probe = probe_oof(x, df.type.to_numpy(), df.fold.to_numpy())
    base = df.set_index("patient")[["group", "type", "fold"]]
    options = {"network": head, "probe": probe, "blend": (head + probe) / 2}
    res = {n: metrics.bootstrap(base.assign(**dict(zip(columns, v.T))), metrics.type_report, a.bootstrap) for n, v in options.items()}
    best = max(res, key=lambda n: macro({k: v["value"] for k, v in res[n].items()}))
    shown = [t for t in TYPES if res[best][f"auroc_{t}"]["ci95"][0] >= MIN_AUROC_LOW]
    out = {"children": {t: int((df.type == i).sum()) for i, t in enumerate(TYPES)}, "options": res, "best": best, "named_defects": shown,
           "other_defects": [t for t in TYPES if t not in shown]}
    (a.run / "types.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame({"patient": df.patient, "fold": df.fold, "diagnosis": df.diagnosis,
                  **{f"{n}_{t}": v[:, i] for n, v in options.items() for i, t in enumerate(TYPES)}}).to_csv(a.run / "types_oof.csv", index=False)
    print("children:", out["children"])
    for n, r in res.items():
        print(f"{n:8s} top-1 {r['top1']['value']:.2f} (chance {r['chance']['value']:.2f})  "
              + "  ".join(f"{t} {r[f'auroc_{t}']['value']:.2f} [{r[f'auroc_{t}']['ci95'][0]:.2f}; {r[f'auroc_{t}']['ci95'][1]:.2f}]" for t in TYPES))
    print(f"best: {best}; named: {shown}; shown as \"other defect\": {out['other_defects']}")


if __name__ == "__main__":
    main()
