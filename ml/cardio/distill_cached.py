"""Denoising distillation without a GPU: the large teacher answers once, a middle-sized student learns from its answers for many epochs.

Why a middle-sized one. At the same 5% bounds the served cnn24 leaves 26% of the children "unclear", the large transformer 14.5% and an
EfficientNetV2-B0 trained on the labels alone 15.9% (out of fold): the small network lacks capacity, the middle one does not. It is about
fourteen times lighter than the transformer, so a CPU can train it as long as the teacher does not have to run in every epoch.

How. For the training people of a fold, `repeats` bags of four augmented crops each are drawn once and kept (40% of them mixed with another
patient's, as in cardio.train); the teacher of the same fold hears them clean and its answers are kept too. The student sees the same crops
in every epoch, half of them with other household noise or speech (0-20 dB, the training part only), so it learns to give the teacher's
clean answer from a noisy recording. A mixed bag has no label of its own: it teaches through the teacher alone.
Nobody of the held-out fold is heard by the teacher or by the student: the out-of-fold answers stay honest.

  python -m cardio.distill_cached --root data --teacher <run> --noise data --out runs/mid --folds 0 --hours 10.5
"""
import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import augment
from .config import BAG, IGNORE, WINDOW
from .distill import ALPHA, TEMPERATURE, distill_loss, load_teacher
from .model import HeartNet
from .train import bags, fit, load_signals, predict, read_manifest, sampling_weights, type_weights

MIXED = 0.4


def draw(b: pd.DataFrame, signals: dict, weights: np.ndarray, repeats: int, seed: int, folder: Path) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """(clean crops [n, BAG, WINDOW] on disk, table of the bags, murmur label of every crop): repeats x every patient, in this order."""
    n = repeats * len(b)
    x = np.lib.format.open_memmap(folder / "crops.npy", mode="w+", dtype=np.float16, shape=(n, BAG, WINDOW))
    recs, murmurs = b.recs.tolist(), b.murmurs.tolist()
    marks, mixed = np.full((n, BAG), IGNORE), np.zeros(n, bool)

    def crops(p: int, rng) -> tuple[np.ndarray, np.ndarray]:
        pick = np.resize(rng.permutation(len(recs[p])), BAG)
        w = np.stack([augment(signals[recs[p][k]], rng) for k in pick])
        return w / (np.sqrt(np.mean(np.square(w), axis=1, keepdims=True)) + 1e-8), np.array([murmurs[p][k] for k in pick])

    for i in range(n):
        rng = np.random.default_rng((seed, i))
        w, marks[i] = crops(i % len(b), rng)
        if rng.random() < MIXED:
            lam, (other, _) = float(rng.beta(0.3, 0.3)), crops(int(rng.choice(len(b), p=weights)), rng)
            w, mixed[i], marks[i] = lam * w + (1 - lam) * other, True, IGNORE
        x[i] = np.clip(w, -1000, 1000)
    x.flush()
    t = pd.DataFrame({"patient": np.tile(b.patient, repeats), "pathology": np.tile(b.pathology, repeats),
                      "weight": np.where(mixed, 0.0, np.tile(b.weight, repeats)), "type": np.where(mixed, IGNORE, np.tile(b.type, repeats)),
                      "mixed": mixed, "draw": np.tile(weights, repeats)})
    return x, t, marks


@torch.no_grad()
def ask(teacher: HeartNet, x: np.ndarray, batch: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The teacher's answers to every bag: patient logit [n], murmur logits [n, BAG, 3], defect logits [n, 3]."""
    out, t0 = [], time.time()
    for i in range(0, len(x), batch):
        out.append([v.float().numpy() for v in teacher.bag(torch.from_numpy(np.asarray(x[i:i + batch], np.float32)))])
        if i // batch % 100 == 0:
            print(f"  teacher {i}/{len(x)} bags, {time.time() - t0:.0f} s", flush=True)
    return tuple(np.concatenate(v) for v in zip(*out))


class CachedBags(Dataset):
    def __init__(self, x, t: pd.DataFrame, marks: np.ndarray, answers, noise: list[np.ndarray], seed: int, share: float, snr: tuple[float, float]):
        self.x, self.marks, self.answers, self.noise = x, marks, answers, noise
        self.pathology, self.weight, self.kind = t.pathology.to_numpy(), t.weight.to_numpy(np.float32), t.type.to_numpy()
        self.seed, self.share, self.snr, self.epoch = seed, share, snr, 0

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        from .foundation import Corpus, unit
        rng = np.random.default_rng((self.seed, self.epoch, i, int(torch.randint(1 << 31, ()))))
        x = np.array(self.x[i], np.float32)
        for j in range(len(x)):
            if self.noise and rng.random() < self.share:
                c = self.noise[int(rng.integers(len(self.noise)))]
                x[j] = unit(x[j]) + Corpus.crop(c, 0, len(c), rng, pad=True) * np.float32(10 ** (-rng.uniform(*self.snr) / 20))
        a, b, c = self.answers
        return (torch.from_numpy(x), np.float32(a[i]), torch.from_numpy(b[i]), torch.from_numpy(c[i]), torch.from_numpy(self.marks[i]),
                int(self.pathology[i]), self.weight[i], int(self.kind[i]))


def criterion(student, t_bag, t_murmur, t_type, murmur, pathology, weight, kind, **options):
    return distill_loss((student, (t_bag, t_murmur, t_type)), murmur, pathology, weight, kind, **options)


def seconds_per_step(model: HeartNet, ds: CachedBags, batch: int, loss, steps: int = 4) -> float:
    """Measured, not guessed: how long a training step takes here, with the better of the thread counts (the choice stays set)."""
    items = [ds[i] for i in range(min(batch, len(ds)))]
    x, *y = (torch.stack([torch.as_tensor(v[k]) for v in items]) for k in range(len(items[0])))
    best = (np.inf, torch.get_num_threads())
    model.train()
    for threads in sorted({torch.get_num_threads(), os.cpu_count() or 1}):
        torch.set_num_threads(threads)
        for i in range(steps + 1):
            if i == 1:
                t0 = time.time()                                    # the first step warms up
            loss(model.bag(x), *y).backward()
        best = min(best, ((time.time() - t0) / steps, threads))
    model.zero_grad(set_to_none=True)
    torch.set_num_threads(best[1])
    print(f"{best[0]:.1f} s per step of {batch} patients with {best[1]} threads", flush=True)
    return best[0]


def train_fold(df: pd.DataFrame, signals: dict, noise: list[np.ndarray], fold: int, a, started: float) -> None:
    out = a.out / f"fold{fold}"
    if (out / "done.json").exists():
        print(f"fold {fold}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    a.cache.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + fold)
    b = bags(df[df.fold != str(fold)])
    weights = sampling_weights(b)
    x, t, marks = draw(b, signals, weights, a.repeats, a.seed + fold, a.cache)
    print(f"fold {fold}: {len(b)} patients, {len(t)} bags kept, {t.mixed.mean():.0%} mixed", flush=True)
    kept = out / "answers.npz"                                       # small, and hours of work: a restart does not ask again
    if kept.exists() and len(np.load(kept)["bag"]) == len(x):
        answers = tuple(np.load(kept)[k] for k in ("bag", "murmur", "type"))
    else:
        teacher = load_teacher(a.teacher, fold, torch.device("cpu"))
        teacher.frontend.fast = True
        answers = ask(teacher, x)
        np.savez(kept, bag=answers[0], murmur=answers[1], type=answers[2])
        del teacher
    ds = CachedBags(x, t, marks, answers, noise, a.seed + fold, a.noise_share, (a.snr_low, a.snr_high))
    student = HeartNet(a.backbone, pretrained=not a.no_pretrained)
    student.frontend.fast = True                                    # the FFT form of the same spectrum: a CPU's convolution is far slower
    loss = partial(criterion, defect_weight=type_weights(b), alpha=a.alpha, t=a.temperature)
    if a.epochs is None:                                            # as many epochs as the time left allows; the schedule ends with them
        step = seconds_per_step(student, ds, a.batch, loss)
        left = a.hours * 3600 - (time.time() - started) - a.reserve * 60
        a.epochs = int(np.clip(left / (step * (a.bags // a.batch) * 1.1), a.min_epochs, a.max_epochs))
        print(f"{left / 3600:.1f} h left: {a.epochs} epochs", flush=True)
    a.mixup = 0.0                                                    # mixed already, when the teacher listened
    ema = fit(student, ds, t["draw"].to_numpy() / a.repeats, a.bags, loss, a, fold, out, torch.device("cpu"))
    va = df[df.fold == str(fold)]
    if len(va):
        predict(ema, va, signals, torch.device("cpu"), batch=32).to_csv(out / "oof.csv", index=False)
    (out / "done.json").write_text(json.dumps({"epochs": a.epochs, "backbone": a.backbone, "teacher": a.teacher.name, "alpha": a.alpha,
                                               "temperature": a.temperature, "repeats": a.repeats, "noise_share": a.noise_share,
                                               "snr_db": [a.snr_low, a.snr_high]}))


def main() -> None:
    from .noise_eval import clips
    started = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--noise", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache_distill"), help="the kept crops: about 850 MB, not a result")
    p.add_argument("--backbone", default="tf_efficientnetv2_b0.in1k")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--folds", type=int, nargs="+", required=True)
    p.add_argument("--repeats", type=int, default=10, help="bags kept per patient")
    p.add_argument("--bags", type=int, default=2400, help="bags per epoch")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--hours", type=float, default=10.5, help="for everything; decides the number of epochs")
    p.add_argument("--reserve", type=float, default=40, help="minutes kept for the evaluation")
    p.add_argument("--epochs", type=int, help="fixed instead of decided by the time")
    p.add_argument("--min-epochs", type=int, default=10)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--people", type=int, default=0, help="patients per dataset and fold (a trial run)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--temperature", type=float, default=TEMPERATURE)
    p.add_argument("--noise-share", type=float, default=0.5)
    p.add_argument("--snr-low", type=float, default=0.0)
    p.add_argument("--snr-high", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = read_manifest(a.root)
    df = df[df.fold != "test"].reset_index(drop=True)              # locked people never enter this process
    if a.people:
        few = df.drop_duplicates("patient").groupby(["dataset", "fold", "pathology"]).head(a.people).patient
        df = df[df.patient.isin(few)].reset_index(drop=True)
    noise = clips(a.noise, part="train")
    print(f"{df.patient.nunique()} patients, {len(noise)} noise clips (training part)", flush=True)
    signals = load_signals(df, a.root)
    for fold in a.folds:
        train_fold(df, signals, noise, fold, a, started)


if __name__ == "__main__":
    main()
