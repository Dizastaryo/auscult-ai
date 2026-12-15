"""Knowledge distillation: a small fast network (student) learns the answers of the chosen large one (teacher) as well as the doctors' labels.

Student of fold k learns from the teacher of fold k: both were trained on the same people and neither has seen fold k, so the student's
out-of-fold scores stay honest and its thresholds are tuned on them exactly like any other run (cardio.evaluate).
The teacher looks at the same augmented (and mixed) crops as the student, in eval mode, without gradients.

    python -m cardio.distill --root data --teacher runs/children/m2d_zoom --out runs/student --backbone cnn24
    python -m cardio.distill --task adults --root data --teacher runs/adults/m2d --out runs/adults/student --backbone cnn24
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import adult, adult_train
from .config import CV_FOLDS
from .model import AdultNet, HeartNet
from .train import Bags, bags, fit, load_signals, loss_fn, predict, read_manifest, sampling_weights, type_weights

ALPHA = 0.7          # share of the teacher in the loss
TEMPERATURE = 2.0    # softens both answers, so the student also learns how sure the teacher is


def soft_bce(student: torch.Tensor, teacher: torch.Tensor, t: float) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(student.float() / t, torch.sigmoid(teacher.float() / t))


def soft_ce(student: torch.Tensor, teacher: torch.Tensor, t: float) -> torch.Tensor:
    s, q = student.reshape(-1, student.shape[-1]).float(), teacher.reshape(-1, teacher.shape[-1]).float()
    return F.kl_div(F.log_softmax(s / t, 1), F.log_softmax(q / t, 1), log_target=True, reduction="batchmean")


def distill_loss(out, murmur, pathology, weight, kind, defect_weight=None, alpha: float = ALPHA, t: float = TEMPERATURE, aux: float = 0.5):
    """out = (student bag outputs, teacher bag outputs). Labels as in cardio.train.loss_fn.
    The teacher's view counts for everybody, also for the ill whose disease cannot be heard (weight 0 in the labelled part)."""
    student, teacher = out
    hard = loss_fn(student, murmur, pathology, weight, kind, defect_weight)
    soft = soft_bce(student[0], teacher[0], t) + aux * soft_ce(student[1], teacher[1], t) + aux * soft_ce(student[2], teacher[2], t)
    return (1 - alpha) * hard + alpha * t * t * soft


def adult_distill_loss(out, steps, ef, alpha: float = ALPHA, t: float = TEMPERATURE, aux: float = 0.5):
    """Adults: out = (student [B, 6], teacher [B, 6]): five ordered EF logits and the standardised EF, labels as in cardio.adult_train.loss_fn.
    The ordered questions are softened like the children's answer; the teacher's EF number is followed directly."""
    student, teacher = out
    hard = adult_train.loss_fn(student, steps, ef)
    w = adult_train.STEP_WEIGHT.to(student.device)
    raw = F.binary_cross_entropy_with_logits(student[:, :-1].float() / t, torch.sigmoid(teacher[:, :-1].float() / t), reduction="none")
    soft = t * t * (raw * w).sum(1).mean() / w.sum() + aux * F.smooth_l1_loss(student[:, -1].float(), teacher[:, -1].float())
    return (1 - alpha) * hard + alpha * soft


def load_teacher(run: Path, fold: int, device, net=HeartNet):
    d = run / f"fold{fold}"
    m = net(json.loads((d / "done.json").read_text())["backbone"])
    m.load_state_dict({k: v.float() for k, v in torch.load(d / "model.pt", map_location="cpu", weights_only=True).items()})
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(device).eval()


class NoisyBags(Bags):
    """Denoising distillation: every crop twice, clean for the teacher and, with probability `share`, with household noise or speech at a
    random 0-20 dB for the student. The noise is the training part only (cardio.noise_eval keeps the held-out part for the test)."""

    def __init__(self, b, signals, seed: int, noise: list[np.ndarray], share: float, snr: tuple[float, float]):
        super().__init__(b, signals, seed)
        self.noise, self.share, self.snr = noise, share, snr

    def __getitem__(self, i):
        from .foundation import Corpus, unit
        x, *rest = super().__getitem__(i)
        rng = np.random.default_rng((self.seed, self.epoch, i, int(torch.randint(1 << 31, ())), 1))
        noisy = x.clone()
        for j in range(len(x)):
            if rng.random() < self.share:
                c = self.noise[int(rng.integers(len(self.noise)))]
                n = Corpus.crop(c, 0, len(c), rng, pad=True)
                noisy[j] = torch.from_numpy(unit(x[j].numpy()) + n * np.float32(10 ** (-rng.uniform(*self.snr) / 20)))
        return torch.stack([x, noisy]), *rest


def children_parts(df, signals, fold: int, a):
    tr = bags(df[df.fold != str(fold)])
    ds = NoisyBags(tr, signals, a.seed + fold, a.noise_clips, a.noise_share, (a.snr_low, a.snr_high)) if a.noise_clips else Bags(tr, signals, a.seed + fold)
    return (HeartNet, ds, sampling_weights(tr),
            partial(distill_loss, defect_weight=type_weights(tr), alpha=a.alpha, t=a.temperature), predict)


def adult_parts(df, signals, fold: int, a):
    tr = adult_train.people(df[df.fold != str(fold)])
    return (AdultNet, adult_train.People(tr, signals, a.seed + fold), adult_train.sampling_weights(tr),
            partial(adult_distill_loss, alpha=a.alpha, t=a.temperature), adult_train.predict)


def train_fold(df, signals, fold: int, a, device) -> None:
    out = a.out / f"fold{fold}"
    if (out / "done.json").exists():
        print(f"fold {fold}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + fold)
    net, ds, weights, criterion, predict_fn = (adult_parts if a.task == "adults" else children_parts)(df, signals, fold, a)
    teacher = load_teacher(a.teacher, fold, device, net)
    student = net(a.backbone, pretrained=not a.no_pretrained).to(device)
    ema = fit(student, ds, weights, a.bags or len(ds), criterion, a, fold, out, device, teacher=teacher)
    del teacher
    va = df[df.fold == str(fold)]
    if len(va):
        predict_fn(ema, va, signals, device).to_csv(out / "oof.csv", index=False)
    (out / "done.json").write_text(json.dumps({"epochs": a.epochs, "backbone": a.backbone, "teacher": str(a.teacher), "alpha": a.alpha,
                                               "temperature": a.temperature}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--task", choices=["children", "adults"], default="children")
    p.add_argument("--teacher", type=Path, required=True, help="run with fold*/model.pt of the teacher")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", default="cnn24")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--temperature", type=float, default=TEMPERATURE)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bags", type=int, default=None, help="bags (children) or people (adults) per epoch; default 2400 / 1200")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(CV_FOLDS)))
    p.add_argument("--noise", type=Path, help="children: folder with noise recordings for denoising distillation (training part only)")
    p.add_argument("--noise-share", type=float, default=0.5, help="share of the student's crops that get noise")
    p.add_argument("--snr-low", type=float, default=0.0)
    p.add_argument("--snr-high", type=float, default=20.0)
    a = p.parse_args()
    a.noise_clips = []
    if a.noise is not None:
        from .noise_eval import clips
        a.noise_clips = clips(a.noise, part="train")
        print(f"denoising distillation: {len(a.noise_clips)} noise clips, {a.noise_share:.0%} of the crops, {a.snr_low:g}-{a.snr_high:g} dB", flush=True)
    a.bags = a.bags if a.bags is not None else (1200 if a.task == "adults" else 2400)
    missing = [k for k in a.folds if not (a.teacher / f"fold{k}" / "model.pt").exists()]
    if missing:
        raise SystemExit(f"teacher has no weights for folds {missing}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({**{k: v for k, v in vars(a).items() if k != "noise_clips"}, "folds": None, "exclude": [],
                                                 "noise_clips": len(a.noise_clips)}, default=str, indent=1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.task == "adults":
        df = adult.read(a.root)
        df = df[df.fold != "community"].reset_index(drop=True)      # the second hospital never enters training
        who = {"adults": df.patient.nunique()}
    else:
        df = read_manifest(a.root)
        df = df[df.fold != "test"].reset_index(drop=True)        # locked people never enter this process
        who = df.groupby("dataset").patient.nunique().to_dict()
    print(f"{a.task} student {a.backbone} <- teacher {a.teacher.name} on {device}: {who} people", flush=True)
    signals = load_signals(df, a.root)
    for fold in a.folds:
        train_fold(df, signals, fold, a, device)


if __name__ == "__main__":
    main()
