"""Cross-validated training with resume: python -m cardio.train --root data --out runs/base"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import dsp
from .augment import augment
from .config import ABSENT, CV_FOLDS, IGNORE, PRESENT, UNKNOWN
from .model import CardioNet

CLASS_WEIGHT = {ABSENT: 1.0, PRESENT: 4.0, UNKNOWN: 2.0}
ID_COLUMNS = ["rec_id", "patient", "group", "dataset", "source", "location", "murmur", "patient_murmur", "abnormal"]


def load_signal(rec_id: str, path: str, cache: Path) -> np.ndarray:
    f = cache / (rec_id.replace("/", "__") + ".npy")
    if f.exists():
        return np.load(f)
    x = dsp.load(path)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(f, x)
    return x


def load_signals(df: pd.DataFrame, root: Path) -> dict[str, np.ndarray]:
    return {r.rec_id: load_signal(r.rec_id, r.path, root / "cache") for r in df.itertuples()}


class Recordings(Dataset):
    def __init__(self, df: pd.DataFrame, signals: dict[str, np.ndarray], seed: int):
        self.rows = list(df[["rec_id", "murmur", "abnormal"]].itertuples(index=False))
        self.signals, self.seed, self.epoch = signals, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng((self.seed, self.epoch, i))
        return torch.from_numpy(augment(self.signals[r.rec_id], rng)), int(r.murmur), int(r.abnormal)


def mixup(x: torch.Tensor, rng: np.random.Generator):
    lam = float(rng.beta(0.3, 0.3))
    perm = torch.randperm(len(x), device=x.device)
    x = x / (x.pow(2).mean(1, keepdim=True).sqrt() + 1e-8)  # mix at equal level, the model normalises anyway
    return lam * x + (1 - lam) * x[perm], perm, lam


def loss_fn(out, murmur, abnormal, w):
    lm = F.cross_entropy(out[0], murmur, weight=w, ignore_index=IGNORE, label_smoothing=0.05)
    ok = abnormal != IGNORE
    la = F.binary_cross_entropy_with_logits(out[1][ok], abnormal[ok].float()) if ok.any() else lm.new_zeros(())
    return lm + 0.5 * la


@torch.no_grad()
def predict(model, df: pd.DataFrame, signals: dict[str, np.ndarray], device, batch: int = 256) -> pd.DataFrame:
    """One row of logits per window. Calibration and averaging happen later, exactly as on the phone."""
    model.eval()
    wins = [dsp.windows(signals[r]) for r in df.rec_id]
    x, owner = np.concatenate(wins), np.repeat(np.arange(len(wins)), [len(w) for w in wins])
    m, a = [], []
    for i in range(0, len(x), batch):
        o = model(torch.from_numpy(x[i:i + batch]).to(device))
        m.append(o[0].float().cpu().numpy())
        a.append(o[1].float().cpu().numpy())
    m, a = np.concatenate(m), np.concatenate(a)
    out = df[ID_COLUMNS].iloc[owner].reset_index(drop=True)
    for c in range(3):
        out[f"logit_{c}"] = m[:, c]
    out["logit_abnormal"] = a
    return out


def train_fold(df, signals, fold: int, a, device) -> None:
    """Fixed epoch budget + EMA weights. No checkpoint selection on the validation fold, so OOF scores stay honest."""
    out = a.out / f"fold{fold}"
    if (out / "done.json").exists():
        print(f"fold {fold}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + fold)
    tr, va = df[df.fold != str(fold)], df[df.fold == str(fold)]
    ds = Recordings(tr, signals, a.seed + fold)
    dl = DataLoader(ds, a.batch, shuffle=True, drop_last=len(tr) > a.batch, num_workers=a.workers, pin_memory=device.type == "cuda")
    model = CardioNet(a.width).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    w = torch.tensor([CLASS_WEIGHT[c] for c in range(3)], device=device)
    parts = (("model", model), ("ema", ema), ("opt", opt), ("sched", sched), ("scaler", scaler))
    start, ck = 0, out / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location=device, weights_only=True)
        for k, obj in parts:
            obj.load_state_dict(s[k])
        start = s["epoch"] + 1
        print(f"fold {fold}: resume from epoch {start}")
    for epoch in range(start, a.epochs):
        ds.epoch, t0, total = epoch, time.time(), 0.0
        rng = np.random.default_rng((a.seed, fold, epoch))
        model.train()
        for x, murmur, abnormal in dl:
            x, murmur, abnormal = x.to(device), murmur.to(device), abnormal.to(device)
            with torch.autocast(device.type, enabled=amp):
                if rng.random() < 0.5:
                    x, perm, lam = mixup(x, rng)
                    o = model(x)
                    loss = lam * loss_fn(o, murmur, abnormal, w) + (1 - lam) * loss_fn(o, murmur[perm], abnormal[perm], w)
                else:
                    loss = loss_fn(model(x), murmur, abnormal, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            with torch.no_grad():
                d = min(0.995, (1 + sched.last_epoch) / (10 + sched.last_epoch))
                for pe, p in zip(ema.state_dict().values(), model.state_dict().values()):
                    if pe.dtype.is_floating_point:
                        pe.lerp_(p, 1 - d)
                    else:
                        pe.copy_(p)
        print(f"fold {fold} epoch {epoch + 1}/{a.epochs} loss {total / len(dl):.4f} {time.time() - t0:.1f}s", flush=True)
        tmp = ck.with_suffix(".tmp")
        torch.save({**{k: obj.state_dict() for k, obj in parts}, "epoch": epoch}, tmp)
        tmp.replace(ck)
    torch.save(ema.state_dict(), out / "model.pt")
    predict(ema, va, signals, device).to_csv(out / "oof.csv", index=False)
    (out / "done.json").write_text(json.dumps({"epochs": a.epochs, "width": a.width}))
    ck.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/base"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(CV_FOLDS)))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps(vars(a), default=str, indent=1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(a.root / "manifest.csv", dtype={"fold": str}, keep_default_na=False)
    df = df[~df.fold.isin(["test", "external"])]  # locked data never enters this process
    print(f"{device}: {len(df)} recordings, {df.group.nunique()} people", flush=True)
    signals = load_signals(df, a.root)
    for fold in a.folds:
        train_fold(df, signals, fold, a, device)


if __name__ == "__main__":
    main()
