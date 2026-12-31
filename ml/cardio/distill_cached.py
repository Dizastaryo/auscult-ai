"""Denoising distillation without a GPU: the large teacher answers once, a middle-sized student learns from its answers for many epochs.

Why a middle-sized one. At the same 5% bounds the served cnn24 leaves 26% of the children "unclear", the large transformer 14.5% and an
EfficientNetV2-B0 trained on the labels alone 15.9% (out of fold): the small network lacks capacity, the middle one does not. It is about
fourteen times lighter than the transformer, so a CPU can train it as long as the teacher does not have to run in every epoch.

How. For the training people of a fold, `repeats` bags of four augmented crops each are drawn once and kept (40% of them mixed with another
patient's, as in cardio.train); the teacher of the same fold hears them clean and its answers are kept too. The student sees the same crops
in every epoch, half of them with other household noise or speech (0-20 dB, the training part only) and half of the bags through a made-up
stethoscope (a smooth response of +-20 dB, one for all crops of a patient), so it learns to give the teacher's answer to the plain recording
from a noisy one and from an unfamiliar device (ml/docs/device.md: correcting the device afterwards hides murmurs). A mixed bag has no label of its own: it teaches through the teacher alone.
Nobody of the held-out fold is heard by the teacher or by the student: the out-of-fold answers stay honest.

The two halves may run on different machines: "answers" needs the teacher (a gigabyte of weights), "train" needs only its answers, a few
hundred kilobytes. The crops are drawn from fixed seeds; a sample of them travels with the answers and must match, or the training stops.

  python -m cardio.distill_cached answers --root data --teacher <run> --out runs/answers --folds 0 1 2 3 4
  python -m cardio.distill_cached train --root data --answers runs/answers --noise data --out runs/mid --folds 0 --hours 5.3 --sessions 2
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
from .equalize import FOREIGN_DB, shape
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
    def __init__(self, x, t: pd.DataFrame, marks: np.ndarray, answers, noise: list[np.ndarray], seed: int, share: float, snr: tuple[float, float],
                 device_share: float = 0.0):
        self.x, self.marks, self.answers, self.noise, self.device_share = x, marks, answers, noise, device_share
        self.pathology, self.weight, self.kind = t.pathology.to_numpy(), t.weight.to_numpy(np.float32), t.type.to_numpy()
        self.seed, self.share, self.snr, self.epoch = seed, share, snr, 0

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        from .foundation import Corpus, unit
        rng = np.random.default_rng((self.seed, self.epoch, i, int(torch.randint(1 << 31, ()))))
        x = np.array(self.x[i], np.float32)
        if rng.random() < self.device_share:                        # the heart goes through the stethoscope, the noise of the room comes after
            gain = rng.uniform(-FOREIGN_DB, FOREIGN_DB, 8)
            x = np.stack([shape(w, gain, np.geomspace(25, 800, 8)) for w in x])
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


def kept_bags(df: pd.DataFrame, signals: dict, fold: int, a):
    """The training people of the fold and their kept crops: the same on every machine, from the seeds."""
    a.cache.mkdir(parents=True, exist_ok=True)
    b = bags(df[df.fold != str(fold)])
    weights = sampling_weights(b)
    x, t, marks = draw(b, signals, weights, a.repeats, a.seed + fold, a.cache)
    print(f"fold {fold}: {len(b)} patients, {len(t)} bags kept, {t.mixed.mean():.0%} mixed", flush=True)
    return b, x, t, marks


def sample(x: np.ndarray) -> np.ndarray:
    """Every 1000th value of every crop: enough to tell that two machines drew the same ones."""
    return np.asarray(x[:, :, ::1000], np.float16)


def answer_fold(df: pd.DataFrame, signals: dict, fold: int, a) -> None:
    f = a.out / f"answers{fold}.npz"
    if f.exists():
        print(f"fold {fold}: already answered")
        return
    _, x, t, _ = kept_bags(df, signals, fold, a)
    teacher = load_teacher(a.teacher, fold, torch.device("cpu"))
    teacher.frontend.fast = True
    bag, murmur, kind = ask(teacher, x)
    np.savez_compressed(f, bag=bag, murmur=murmur, type=kind, sample=sample(x), patient=t.patient.to_numpy(str), repeats=a.repeats, seed=a.seed)
    print(f"fold {fold}: answered", flush=True)


def read_answers(f: Path, x: np.ndarray, t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(f)
    if z["patient"].tolist() != t.patient.tolist():
        raise RuntimeError(f"{f}: the answers are about other patients")
    same = np.isclose(z["sample"], sample(x), atol=0.02).all(axis=(1, 2))
    if same.mean() < 0.999:                                         # rounding may differ between machines, the draw may not
        raise RuntimeError(f"{f}: {(~same).sum()} of {len(same)} crops are not the ones the teacher heard")
    return z["bag"], z["murmur"], z["type"]


def train_fold(df: pd.DataFrame, signals: dict, noise: list[np.ndarray], fold: int, a, started: float) -> bool:
    """True when the fold is finished; False when the time ran out and last.pt waits for the next session."""
    out = a.out / f"fold{fold}"
    if (out / "done.json").exists():
        print(f"fold {fold}: already done")
        return True
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + fold)
    b, x, t, marks = kept_bags(df, signals, fold, a)
    answers = read_answers(a.answers / f"answers{fold}.npz", x, t)
    ds = CachedBags(x, t, marks, answers, noise, a.seed + fold, a.noise_share, (a.snr_low, a.snr_high), a.device_share)
    student = HeartNet(a.backbone, pretrained=not a.no_pretrained)
    student.frontend.fast = True                                    # the FFT form of the same spectrum: a CPU's convolution is far slower
    loss = partial(criterion, defect_weight=type_weights(b), alpha=a.alpha, t=a.temperature)
    plan = out / "plan.json"
    session = a.hours * 3600 - (time.time() - started) - a.reserve * 60
    if a.epochs is None and plan.exists():                          # a later session: the schedule was decided by the first one
        a.epochs = json.loads(plan.read_text())["epochs"]
        seconds_per_step(student, ds, a.batch, loss, steps=2)       # sets the better thread count of this machine
    elif a.epochs is None:                                          # as many epochs as all sessions allow; the schedule ends with them
        step = seconds_per_step(student, ds, a.batch, loss)
        total = session * a.sessions
        a.epochs = int(np.clip(total / (step * (a.bags // a.batch) * 1.15), a.min_epochs, a.max_epochs))
        print(f"{total / 3600:.1f} h in {a.sessions} session(s): {a.epochs} epochs", flush=True)
    plan.write_text(json.dumps({"epochs": a.epochs}))
    a.until = time.time() + session - 60 * a.margin
    a.mixup = 0.0                                                    # mixed already, when the teacher listened
    ema = fit(student, ds, t["draw"].to_numpy() / a.repeats, a.bags, loss, a, fold, out, torch.device("cpu"))
    if ema is None:
        return False
    va = df[df.fold == str(fold)]
    if len(va):
        predict(ema, va, signals, torch.device("cpu"), batch=32).to_csv(out / "oof.csv", index=False)
    (out / "done.json").write_text(json.dumps({"epochs": a.epochs, "backbone": a.backbone, "teacher": a.answers.name, "alpha": a.alpha,
                                               "temperature": a.temperature, "repeats": a.repeats, "noise_share": a.noise_share,
                                               "snr_db": [a.snr_low, a.snr_high], "device_share": a.device_share}))
    return True


def main() -> None:
    from .noise_eval import clips
    started = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("answers", "train"))
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--teacher", type=Path, help="answers: the run with fold*/model.pt of the teacher")
    p.add_argument("--answers", type=Path, help="train: the folder with answers<fold>.npz")
    p.add_argument("--noise", type=Path, help="train: folder with noise recordings (the training part is used)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache_distill"), help="the kept crops: about 850 MB, not a result")
    p.add_argument("--backbone", default="tf_efficientnetv2_b0.in1k")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--folds", type=int, nargs="+", required=True)
    p.add_argument("--repeats", type=int, default=10, help="bags kept per patient")
    p.add_argument("--bags", type=int, default=2400, help="bags per epoch")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--hours", type=float, default=5.3, help="one session, everything included; decides the number of epochs")
    p.add_argument("--sessions", type=int, default=1, help="sessions planned: the first one decides the schedule for all")
    p.add_argument("--reserve", type=float, default=25, help="minutes of every session kept for the evaluation")
    p.add_argument("--margin", type=float, default=15, help="an epoch is started only this many minutes before the session's end")
    p.add_argument("--epochs", type=int, help="fixed instead of decided by the time")
    p.add_argument("--min-epochs", type=int, default=10)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--people", type=int, default=0, help="patients per dataset and fold (a trial run)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--temperature", type=float, default=TEMPERATURE)
    p.add_argument("--noise-share", type=float, default=0.5)
    p.add_argument("--device-share", type=float, default=0.5, help="share of the student's bags heard through a made-up stethoscope")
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
    signals = load_signals(df, a.root)
    if a.command == "answers":
        for fold in a.folds:
            answer_fold(df, signals, fold, a)
        return
    noise = clips(a.noise, part="train")
    print(f"{df.patient.nunique()} patients, {len(noise)} noise clips (training part)", flush=True)
    finished = [train_fold(df, signals, noise, fold, a, started) for fold in a.folds]
    print("finished" if all(finished) else "paused", flush=True)


if __name__ == "__main__":
    main()
