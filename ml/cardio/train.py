"""Cross-validated training with resume: python -m cardio.train --out runs/m2d --backbone m2d --epochs 20"""
import argparse
import copy
import json
import os
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import dsp
from .augment import augment
from .config import ABSENT, BAG, CV_FOLDS, DATASETS, IGNORE, PRESENT, SHARE, SILENT_SHARE, TYPES, UNKNOWN
from .model import HeartNet

MURMUR_WEIGHT = {ABSENT: 1.0, PRESENT: 4.0, UNKNOWN: 2.0}
ID_COLUMNS = ["rec_id", "patient", "group", "dataset", "source", "stratum", "location", "diagnosis", "fold", "patient_murmur", "murmur", "pathology",
              "type", "weight"]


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


def read_manifest(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "manifest.csv", dtype={"fold": str, "diagnosis": str, "location": str}, keep_default_na=False)


def bags(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient; recordings of the patient as a list."""
    return df.groupby("patient", sort=True).agg(dataset=("dataset", "first"), stratum=("stratum", "first"), pathology=("pathology", "first"),
                                                weight=("weight", "first"), type=("type", "first"), recs=("rec_id", list), murmurs=("murmur", list)).reset_index()


def sampling_weights(b: pd.DataFrame) -> np.ndarray:
    """Healthy and ill are drawn equally often inside every stratum (device, campaign, age group), so recognising the stratum tells the
    network nothing about the diagnosis. Strata share by square root: small ones are neither lost nor repeated endlessly."""
    w = np.zeros(len(b))
    present = {d: SHARE[d] for d in b.dataset.unique()}
    for name, share in present.items():
        d = b[b.dataset == name]
        n_stratum = d.groupby("stratum").patient.transform("size")
        heard = d.weight > 0                            # the others only serve the murmur head
        cell = d.groupby([d.stratum, d.pathology, heard]).patient.transform("size")
        part = np.sqrt(n_stratum) / cell * np.where(heard, 1, SILENT_SHARE)
        # Rare defects are drawn more often (square root; the loss does the other half), without changing the share of the cell.
        rare = 1 / np.sqrt(d.groupby("type").patient.transform("size")).where(d.type != IGNORE, 1.0)
        keys = [d.stratum, d.pathology, heard]
        part = (part * rare / (part * rare).groupby(keys).transform("sum") * part.groupby(keys).transform("sum")).to_numpy()
        w[b.index.get_indexer(d.index)] = share * part / part.sum()
    return w / w.sum()


class Bags(Dataset):
    def __init__(self, b: pd.DataFrame, signals: dict[str, np.ndarray], seed: int):
        self.rows = list(b.itertuples(index=False))
        self.signals, self.seed, self.epoch = signals, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        # torch's seed differs per draw, so a patient drawn twice in an epoch is augmented differently
        rng = np.random.default_rng((self.seed, self.epoch, i, int(torch.randint(1 << 31, ()))))
        order = rng.permutation(len(r.recs))
        pick = np.resize(order, BAG)                        # different points first, then other crops of the same ones
        x = np.stack([augment(self.signals[r.recs[k]], rng) for k in pick])
        return torch.from_numpy(x), torch.tensor([r.murmurs[k] for k in pick]), int(r.pathology), np.float32(r.weight), int(r.type)


def masked_mean(loss: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Zero, not NaN, when nothing in the batch carries this label."""
    return (loss * weight).sum() / weight.sum().clamp(min=1e-6)


def type_weights(b: pd.DataFrame) -> torch.Tensor:
    """Together with the square-root sampling this gives every defect the same total influence."""
    n = np.array([max(1, (b.type == i).sum()) for i in range(len(TYPES))])
    w = 1 / np.sqrt(n)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def loss_fn(out, murmur, pathology, weight, kind, defect_weight=None, aux: float = 0.5, smooth: float = 0.05):
    """Diagnosis for everybody whose disease can be heard, murmur where it was annotated (CirCor), defect type where it is known (ZCHSound, ill)."""
    bag_logit, murmur_logit, type_logit = out
    target = pathology.float() * (1 - 2 * smooth) + smooth
    main = masked_mean(F.binary_cross_entropy_with_logits(bag_logit.float(), target, reduction="none"), weight)
    m, t = murmur.reshape(-1), murmur.reshape(-1).clamp(min=0)
    w = torch.tensor([MURMUR_WEIGHT[c] for c in range(3)], device=t.device)[t] * (m != IGNORE)
    sign = masked_mean(F.cross_entropy(murmur_logit.reshape(-1, 3).float(), t, reduction="none", label_smoothing=smooth), w)
    known = (kind != IGNORE).float()
    if defect_weight is not None:
        known = known * defect_weight.to(kind.device)[kind.clamp(min=0)]
    defect = masked_mean(F.cross_entropy(type_logit.float(), kind.clamp(min=0), reduction="none", label_smoothing=smooth), known)
    return main + aux * sign + aux * defect


def mixup(x: torch.Tensor, rng: np.random.Generator):
    lam = float(rng.beta(0.3, 0.3))
    perm = torch.randperm(len(x), device=x.device)
    x = x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8)  # mix at equal level, the model normalises anyway
    return lam * x + (1 - lam) * x[perm], perm, lam


@torch.no_grad()
def predict(model: HeartNet, df: pd.DataFrame, signals: dict[str, np.ndarray], device, batch: int = 128,
            attention: dict | None = None) -> pd.DataFrame:
    """One row per recording: mean window logit and mean murmur probabilities. If `attention` is given, it receives the attention over
    time of every window, {rec_id: [windows, T]}, from the same pass (the server shows it as the explanation)."""
    model.eval()
    wins = [dsp.windows(signals[r]) for r in df.rec_id]
    x, owner = np.concatenate(wins), np.repeat(np.arange(len(wins)), [len(w) for w in wins])
    z, m, k, a = [], [], [], []
    for i in range(0, len(x), batch):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            o = model(torch.from_numpy(x[i:i + batch]).to(device))
        z.append(o[0].float().cpu().numpy())
        m.append(torch.softmax(o[1].float(), 1).cpu().numpy())
        k.append(torch.softmax(o[2].float(), 1).cpu().numpy())
        a.append(o[3].float().cpu().numpy())
    z, m, k, n = np.concatenate(z), np.concatenate(m), np.concatenate(k), np.bincount(owner)
    if attention is not None:
        a = np.concatenate(a)
        attention.update({r: a[owner == j] for j, r in enumerate(df.rec_id)})
    out = df[ID_COLUMNS].reset_index(drop=True)
    out["logit"] = np.bincount(owner, z) / n
    out["p_present"], out["p_unknown"] = np.bincount(owner, m[:, PRESENT]) / n, np.bincount(owner, m[:, UNKNOWN]) / n
    for j, name in enumerate(TYPES):
        out[f"p_{name}"] = np.bincount(owner, k[:, j]) / n
    out["sharpness"] = float(model.sharpness)
    return out


def param_groups(model, lr: float, decay: float):
    """A pretrained backbone moves slower than the new heads."""
    slow = 1.0 if model.name.startswith("cnn") else 0.05 if model.name.startswith("m2d") else 0.3
    back = {id(p) for p in model.backbone.parameters()}
    return [{"params": [p for p in model.parameters() if id(p) in back], "lr": lr * slow, "weight_decay": decay},
            {"params": [p for p in model.parameters() if id(p) not in back], "lr": lr, "weight_decay": decay}]


def outputs(model, teacher, x):
    """x [B, BAG, WINDOW]; or [B, 2, BAG, WINDOW] from cardio.distill.NoisyBags: the clean crops for the teacher, the same crops with noise
    for the student, which so learns to give the teacher's clean answer from a noisy recording."""
    clean = x
    if x.ndim == 4:
        clean, x = x[:, 0], x[:, 1]
    out = model.bag(x)
    if teacher is None:
        return out
    with torch.no_grad():
        return out, teacher.bag(clean)


def fit(model, ds, weights: np.ndarray, per_epoch: int, criterion, a, fold: int, out: Path, device, teacher=None):
    """Fixed epoch budget + EMA weights, resumable after every epoch. No checkpoint selection on the validation fold, so out-of-fold scores
    stay honest. criterion(model.bag(x), *labels); with a teacher (cardio.distill) criterion((model.bag(x), teacher.bag(x)), *labels).
    Saves model.pt and returns the EMA model; None when it stopped at the time a.until with last.pt to resume from."""
    dl = DataLoader(ds, a.batch, sampler=WeightedRandomSampler(torch.from_numpy(weights), per_epoch, replacement=True),
                    drop_last=per_epoch > a.batch, num_workers=a.workers, pin_memory=device.type == "cuda")
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(param_groups(model, a.lr, 1e-2))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in opt.param_groups], total_steps=a.epochs * len(dl), pct_start=0.1)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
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
        for batch in dl:
            x, *y = (v.to(device, non_blocking=True) for v in batch)
            with torch.autocast(device.type, enabled=amp):
                if rng.random() < getattr(a, "mixup", 0.4):
                    x, perm, lam = mixup(x, rng)
                    o = outputs(model, teacher, x)
                    loss = lam * criterion(o, *y) + (1 - lam) * criterion(o, *(v[perm] for v in y))
                else:
                    loss = criterion(outputs(model, teacher, x), *y)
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
        mean = total / len(dl)
        print(f"fold {fold} epoch {epoch + 1}/{a.epochs} loss {mean:.4f} {time.time() - t0:.1f}s", flush=True)
        if not np.isfinite(mean):
            raise RuntimeError("loss is not finite")
        tmp = ck.with_suffix(".tmp")
        torch.save({**{k: obj.state_dict() for k, obj in parts}, "epoch": epoch}, tmp)
        tmp.replace(ck)
        if epoch + 1 < a.epochs and time.time() > getattr(a, "until", float("inf")):
            print(f"fold {fold}: paused after epoch {epoch + 1}, resumes from {ck.name}", flush=True)
            return None
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, out / "model.pt")   # half the size
    ck.unlink(missing_ok=True)
    return ema


def train_fold(df, signals, fold: int, a, device) -> None:
    out = a.out / f"fold{fold}"
    if (out / "done.json").exists():
        print(f"fold {fold}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + fold)
    tr, va = bags(df[df.fold != str(fold)]), df[df.fold == str(fold)]
    model = HeartNet(a.backbone, pretrained=not a.no_pretrained).to(device)
    ema = fit(model, Bags(tr, signals, a.seed + fold), sampling_weights(tr), a.bags or len(tr),
              partial(loss_fn, defect_weight=type_weights(tr)), a, fold, out, device)
    if len(va):
        predict(ema, va, signals, device).to_csv(out / "oof.csv", index=False)
    (out / "done.json").write_text(json.dumps({"epochs": a.epochs, "backbone": a.backbone}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[], choices=DATASETS, help="datasets hidden from training, for transfer tests")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bags", type=int, default=2400, help="patients drawn per epoch (0: as many as there are)")
    p.add_argument("--batch", type=int, default=24, help="patients per step, each with 4 windows; 12 for M2D")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(CV_FOLDS)))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({**vars(a), "folds": None, "m2d_weights": os.environ.get("M2D_WEIGHTS")}, default=str, indent=1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = read_manifest(a.root)
    df = df[(df.fold != "test") & ~df.dataset.isin(a.exclude)].reset_index(drop=True)   # locked people never enter this process
    print(f"{a.backbone} on {device}: {df.groupby('dataset').patient.nunique().to_dict()} patients", flush=True)
    signals = load_signals(df, a.root)
    for fold in a.folds:
        train_fold(df, signals, fold, a, device)


if __name__ == "__main__":
    main()
