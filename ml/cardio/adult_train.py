"""Training of the adult model (pump function) on the authors' folds: python -m cardio.adult_train --out runs/m2d --backbone m2d --epochs 15

Only 60 of 500 people have EF <= 0.40, but everybody has an exact EF. The network therefore learns five ordered questions
("EF <= 40, 50, 55, 60, 65%?") and the number itself, so all 500 people teach.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from . import dsp
from .adult import LOW_EF, SITES, read
from .augment import augment
from .config import CV_FOLDS
from .model import EF_STEPS, AdultNet
from .train import fit, load_signals

EF_MEAN, EF_STD = 0.58, 0.13
STEP_WEIGHT = torch.tensor([1.0, 0.5, 0.3, 0.3, 0.3])       # the clinical question counts most


def people(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["patient", "site"]).groupby("patient", sort=True).agg(ef=("ef", "first"), recs=("rec_id", list)).reset_index()


def sampling_weights(p: pd.DataFrame) -> np.ndarray:
    """Low EF 25%, borderline 15%, the rest 60% of the draws."""
    group = np.select([p.ef <= LOW_EF, p.ef <= 0.5], [0, 1], 2)
    share = np.array([0.25, 0.15, 0.60])
    n = np.bincount(group, minlength=3)
    w = share[group] / n[group]
    return w / w.sum()


class People(Dataset):
    def __init__(self, p: pd.DataFrame, signals: dict[str, np.ndarray], seed: int):
        self.rows = list(p.itertuples(index=False))
        self.signals, self.seed, self.epoch = signals, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng((self.seed, self.epoch, i, int(torch.randint(1 << 31, ()))))
        x = np.stack([augment(self.signals[k], rng) for k in r.recs])       # one random window from every point
        return torch.from_numpy(x), torch.tensor([float(r.ef <= s) for s in EF_STEPS]), torch.tensor((r.ef - EF_MEAN) / EF_STD, dtype=torch.float32)


def loss_fn(out: torch.Tensor, steps: torch.Tensor, ef: torch.Tensor, smooth: float = 0.05) -> torch.Tensor:
    """out [B, 6]: five ordered logits and the standardised EF."""
    raw = F.binary_cross_entropy_with_logits(out[:, :-1].float(), steps * (1 - 2 * smooth) + smooth, reduction="none")
    w = STEP_WEIGHT.to(out.device)
    return (raw * w).sum(1).mean() / w.sum() + 0.5 * F.smooth_l1_loss(out[:, -1].float(), ef)


@torch.no_grad()
def predict(model: AdultNet, df: pd.DataFrame, signals: dict[str, np.ndarray], device, batch: int = 128) -> pd.DataFrame:
    """One row per person: mean over the windows of a recording, then over the four recordings."""
    model.eval()
    rows = []
    for person, d in df.groupby("patient", sort=True):
        rec = []
        for k in d.rec_id:
            x = torch.from_numpy(dsp.windows(signals[k]))
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                rec.append(torch.cat([model(x[i:i + batch].to(device))[0].float().cpu() for i in range(0, len(x), batch)]).mean(0))
        m = torch.stack(rec).mean(0).numpy()
        f = d.iloc[0]
        rows.append(dict(patient=person, fold=f.fold, ef=f.ef, low=f.low, irregular=f.irregular, hr_ecg=f.hr_ecg, main_id=f.main_id,
                         **{f"logit_{int(s * 100)}": m[i] for i, s in enumerate(EF_STEPS)}, ef_pred=m[-1] * EF_STD + EF_MEAN))
    return pd.DataFrame(rows)


def train_fold(df: pd.DataFrame, signals, fold: int, a, device) -> None:
    out = a.out / f"fold{fold}"
    if (out / "done.json").exists():
        print(f"fold {fold}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + fold)
    tr, va = people(df[df.fold != str(fold)]), df[df.fold == str(fold)]
    model = AdultNet(a.backbone, pretrained=not a.no_pretrained).to(device)
    ema = fit(model, People(tr, signals, a.seed + fold), sampling_weights(tr), a.bags or len(tr), loss_fn, a, fold, out, device)
    predict(ema, va, signals, device).to_csv(out / "oof.csv", index=False)
    (out / "done.json").write_text(json.dumps({"epochs": a.epochs, "backbone": a.backbone}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bags", type=int, default=1200, help="people drawn per epoch (0: as many as there are)")
    p.add_argument("--batch", type=int, default=24, help="people per step, each with 4 windows; 12 for M2D")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(CV_FOLDS)))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({**vars(a), "folds": None}, default=str, indent=1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = read(a.root)
    df = df[df.fold != "community"].reset_index(drop=True)      # the second hospital never enters training
    assert (df.groupby("patient").size() == len(SITES)).all()
    print(f"{a.backbone} on {device}: {df.patient.nunique()} people, {df.drop_duplicates('patient').low.sum()} with low EF", flush=True)
    signals = load_signals(df, a.root)
    for fold in a.folds:
        train_fold(df, signals, fold, a, device)


if __name__ == "__main__":
    main()
