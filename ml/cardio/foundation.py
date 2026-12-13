"""Heart-sound foundation model: M2D-X further pre-training (Niizumi et al., IEEE/ACM TASLP 2024) on 60 hours of heart recordings, no labels.

The AudioSet M2D (ViT-Base, mask ratio 0.7; the checkpoint 221006-mr7 that holds its predictor and target network too) is trained further on
heart sounds, the way its authors specialised it for respiratory sounds (ICBHI 2017, the M2D-X recipe of their repository):
  - M2D: the online encoder sees 30% of the patches of a noisy spectrogram; the predictor guesses the target network's features of the other
    70%; the target network is a moving average of the online encoder (decay 0.99995 -> 0.99999);
  - offline task: from the same online features, per time step (16 frames), a linear map predicts the features the frozen starting network
    gives the CLEAN recording. It is a denoising task, and it keeps what the network knew;
  - background noise: household and street sounds (ESC-50) and speech (FSDD) mixed into the online input at a power share drawn from 0-0.3
    (0.3 is the authors' best ratio for ICBHI). ESC-50 fold 5 and two FSDD speakers are kept out: cardio.probe tests robustness on them.
Input: our three views (cardio.model.Frontend(80): 32 and 128 ms log-mel and a level-free 64 ms view of 25-800 Hz), what the children's
network "m2d-zoom" sees, so the result drops into it (cardio.model.M2D loads it like the AudioSet weights).

Corpus: the development part of CirCor and ZCHSound, PhysioNet 2016, HFrEF without its community hospital, BMD-HS. No label is read. No
locked-test person enters, and a recording bit-identical to a locked-test or community one is dropped.

  python -m cardio.foundation prepare --root data --work data/foundation --out runs/foundation
  python -m cardio.foundation train --work data/foundation --out runs/foundation --hours 5
"""
import argparse
import copy
import hashlib
import json
import math
import re
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn

from . import dsp
from .config import SAMPLE_RATE, WINDOW
from .model import Frontend

MASK_RATIO = 0.7
GRID = (5, 31)                  # frequency x time patches of an 80 x 496 view: 16 x 16 patches, 5 s
FRAMES = 496
SHARES = {"circor": 0.30, "zchsound": 0.20, "physionet2016": 0.20, "hfref": 0.20, "bmdhs": 0.10}   # children half, adults half
ETA_MAX = 0.3
BATCH = 128                     # the authors' further pre-training: 64 x 2 accumulated
BLR = 3e-4                      # lr = BLR * BATCH / 256, as in M2D
WARMUP = 20 / 600               # 20 of the authors' 600 epochs
EMA = (0.99995, 0.99999)
CLIP = 3.0
WEIGHT_DECAY = 0.05
HELD_NOISE = re.compile(r"(^|[\\/])5-[^\\/]*\.wav$|_(george|lucas)_\d+\.wav$")   # ESC-50 fold 5, FSDD speakers george and lucas


# ---------- corpus

def heart_table(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(corpus, held): recordings for pre-training (rec_id, path, dataset) and those it must not contain (locked test, community hospital)."""
    from .adult import read as read_adults
    from .train import read_manifest
    m = read_manifest(root)
    parts = [m.loc[m.fold != "test", ["rec_id", "path", "dataset"]]]
    held = [m.loc[m.fold == "test", ["rec_id", "path", "dataset"]]]
    if (root / "adult_manifest.csv").exists():
        a = read_adults(root)
        parts.append(a.loc[a.fold != "community", ["rec_id", "path"]].assign(dataset="hfref"))
        held.append(a.loc[a.fold == "community", ["rec_id", "path"]].assign(dataset="hfref"))
    wavs = sorted(p for p in root.rglob("*.wav") if "__MACOSX" not in p.parts and "cache" not in p.parts)
    physionet = [p for p in wavs if p.parent.name.startswith("training-")]          # the "validation" folder holds copies of these
    bmd = [p for p in wavs if p.parent.name == "train" and any(s.startswith("BMD-HS") for s in p.parts)]
    for name, found in (("physionet2016", physionet), ("bmdhs", bmd)):
        parts.append(pd.DataFrame({"rec_id": [f"{name}/{p.stem}" for p in found], "path": [str(p) for p in found], "dataset": name}))
    return pd.concat(parts, ignore_index=True), pd.concat(held, ignore_index=True)


def noise_paths(root: Path) -> list[Path]:
    dirs = [root / d for d in ("esc50", "fsdd", "nonheart") if (root / d).exists()]
    return sorted(p for d in dirs for p in d.rglob("*.wav") if "__MACOSX" not in p.parts and "synth" not in p.parts)


def digest(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def unit(x: np.ndarray) -> np.ndarray:
    return (x / (np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-8)).astype(np.float32)


def write_audio(folder: Path, name: str, signals: list[np.ndarray], table: pd.DataFrame) -> None:
    """One float16 file and a table of where each piece starts: both training processes and the probe read it as a memory map."""
    lengths = np.array([len(x) for x in signals])
    table = table.assign(start=np.concatenate([[0], np.cumsum(lengths)[:-1]]), length=lengths)
    out = np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=np.float16, shape=(int(lengths.sum()),))
    for s, x in zip(table.start, signals):
        out[s:s + len(x)] = np.clip(x, -60000, 60000)
    out.flush()
    table.to_csv(folder / f"{name}.csv", index=False)


def build_corpus(root: Path, work: Path) -> pd.DataFrame:
    from .train import load_signal
    corpus, held = heart_table(root)
    banned = {digest(load_signal(r.rec_id, r.path, root / "cache")) for r in held.itertuples()}
    keep, signals, seen = [], [], set()
    for r in corpus.itertuples():
        x = load_signal(r.rec_id, r.path, root / "cache")
        h = digest(x)
        if h in banned or h in seen or len(x) < 2 * SAMPLE_RATE:   # copies of held-out recordings, duplicates, under 2 s
            continue
        seen.add(h)
        keep.append(r.Index)
        signals.append(unit(x))
    t = corpus.loc[keep, ["rec_id", "dataset"]].reset_index(drop=True)
    dropped = corpus.loc[~corpus.index.isin(keep)]
    if t.rec_id.isin(held.rec_id).any():
        raise RuntimeError("a held-out recording got into the corpus")
    write_audio(work, "corpus", signals, t)
    print(f"corpus: {len(t)} recordings, dropped {len(dropped)} (copies, duplicates, short)")
    return pd.read_csv(work / "corpus.csv")


def build_noise(root: Path, work: Path) -> pd.DataFrame:
    rows, signals = [], []
    for p in noise_paths(root):
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if len(x) < sr // 10:
            continue
        cond = dsp.condition(x, sr)
        raw = dsp.resample(np.asarray(x - x.mean(), dtype=np.float64), sr)
        share = float(np.mean(cond.astype(np.float64) ** 2) / (np.mean(raw ** 2) + 1e-12))
        if share < 0.05 or np.sqrt(np.mean(cond.astype(np.float64) ** 2)) < 1e-4:     # nothing in the heart band
            continue
        rows.append({"name": p.name, "source": "speech" if "_" in p.stem and p.stem[0].isdigit() else "sound",
                     "part": "test" if HELD_NOISE.search(p.as_posix()) else "train"})
        signals.append(unit(cond))
    if not rows:
        raise FileNotFoundError(f"no background noise under {root} (esc50, fsdd)")
    write_audio(work, "noise", signals, pd.DataFrame(rows))
    t = pd.read_csv(work / "noise.csv")
    print("noise clips:", t.groupby(["part", "source"]).size().to_dict())
    return t


class Corpus:
    """Random 5 s crops: a dataset by its share, a recording uniformly, a random place; background noise clips at their own level."""

    def __init__(self, work: Path, shares: dict[str, float] = SHARES, part: str = "train"):
        self.audio = np.load(work / "corpus.npy", mmap_mode="r")
        t = pd.read_csv(work / "corpus.csv")
        self.sets = {d: (g.start.to_numpy(), g.length.to_numpy()) for d, g in t.groupby("dataset") if d in shares}
        self.names = list(self.sets)
        w = np.array([shares[d] for d in self.names])
        self.p = w / w.sum()
        self.noise = np.load(work / "noise.npy", mmap_mode="r")
        n = pd.read_csv(work / "noise.csv")
        n = n[n.part == part]
        self.n_start, self.n_len = n.start.to_numpy(), n.length.to_numpy()

    @staticmethod
    def crop(audio, start: int, length: int, rng, pad: bool = False) -> np.ndarray:
        if length >= WINDOW:
            s = start + int(rng.integers(0, length - WINDOW + 1))
            return np.asarray(audio[s:s + WINDOW], dtype=np.float32)
        x = np.asarray(audio[start:start + length], dtype=np.float32)
        if pad:                                                     # a short sound (a spoken word) somewhere in silence
            out = np.zeros(WINDOW, dtype=np.float32)
            s = int(rng.integers(0, WINDOW - length + 1))
            out[s:s + length] = x
            return out
        return np.tile(x, WINDOW // length + 1)[:WINDOW]

    def batch(self, n: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        clean, noise = np.empty((n, WINDOW), np.float32), np.empty((n, WINDOW), np.float32)
        for i, k in enumerate(rng.choice(len(self.names), n, p=self.p)):
            starts, lengths = self.sets[self.names[k]]
            j = int(rng.integers(len(starts)))
            clean[i] = self.crop(self.audio, starts[j], lengths[j], rng)
            j = int(rng.integers(len(self.n_start)))
            noise[i] = self.crop(self.noise, self.n_start[j], self.n_len[j], rng, pad=True)
        return clean, noise, rng.uniform(0, ETA_MAX, n).astype(np.float32)


def mix(clean: torch.Tensor, noise: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """Power shares 1-eta and eta, the waveform form of M2D-X's log((1-eta) exp(x) + eta exp(noise)) on spectrograms."""
    clean = clean / (clean.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8)
    return (1 - eta)[:, None].sqrt() * clean + eta[:, None].sqrt() * noise


class Views(nn.Module):
    """Waveform [B, WINDOW] -> the three views [B, 3, 80, 496], standardised per view with the corpus' statistics."""

    def __init__(self, mean, std):
        super().__init__()
        self.frontend = Frontend(80)
        self.frontend.fast = True                                   # the FFT form of the same spectrum
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)                                 # always the inference path: no parameters, no augmentation

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            v = self.frontend(x.float())[:, :, :, :FRAMES]
        return (v - self.mean) / self.std


def view_stats(work: Path, n: int = 4096, seed: int = 0) -> tuple[list[float], list[float]]:
    c, rng, views = Corpus(work), np.random.default_rng(seed), Views([0.0] * 3, [1.0] * 3)
    s1, s2, count = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), 0
    for _ in range(0, n, 256):
        clean, _, _ = c.batch(256, rng)
        v = views(torch.from_numpy(clean)).double()
        s1 += v.sum(dim=(0, 2, 3))
        s2 += (v * v).sum(dim=(0, 2, 3))
        count += v[:, 0].numel()
    mean = s1 / count
    return mean.tolist(), (s2 / count - mean ** 2).sqrt().tolist()


# ---------- network

def vit(depth: int = 12):
    from timm.models.vision_transformer import VisionTransformer
    return VisionTransformer(img_size=(80, FRAMES), patch_size=16, in_chans=3, embed_dim=768, depth=depth, num_heads=12, num_classes=0,
                             global_pool="", drop_path_rate=0.0, norm_layer=partial(nn.LayerNorm, eps=1e-6))


def to_frames(tokens: torch.Tensor) -> torch.Tensor:
    """[B, F*T, D] in the patch order of a ViT (frequency major) -> [B, T, F*D]: the features of each time step, M2D's frame features."""
    b, _, d = tokens.shape
    f, t = GRID
    return tokens.reshape(b, f, t, d).permute(0, 2, 1, 3).reshape(b, t, f * d)


def norm_mse(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """M2D's loss: the target standardised per token, then 2 - 2 cos."""
    target = target.float()
    target = (target - target.mean(dim=-1, keepdim=True)) / (target.var(dim=-1, keepdim=True) + 1e-6).sqrt()
    return (2 - 2 * (F.normalize(target, dim=-1) * F.normalize(pred.float(), dim=-1)).sum(dim=-1)).mean()


def gather(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return torch.gather(x, 1, ids[:, :, None].expand(-1, -1, x.shape[-1]))


def slice_pos(pos: torch.Tensor) -> torch.Tensor:
    """Positions of the 5 x 38 grid (6 s) -> the first 31 time steps (5 s), as cardio.model.M2D does for fine-tuning."""
    d = pos.shape[-1]
    return torch.cat([pos[:, :1], pos[:, 1:].reshape(1, GRID[0], -1, d)[:, :, :GRID[1]].reshape(1, GRID[0] * GRID[1], d)], dim=1)


class Duo(nn.Module):
    """M2D-X: online encoder (a timm ViT, so it drops into cardio.model.M2D), predictor, target network and the offline map."""

    def __init__(self, depth: int = 12, decoder_depth: int = 8):
        super().__init__()
        from timm.models.vision_transformer import Block
        self.vit = vit(depth)
        self.vit.pos_embed.requires_grad_(False)                    # fixed in M2D
        self.target_blocks, self.target_norm = copy.deepcopy(self.vit.blocks), copy.deepcopy(self.vit.norm)
        for p in [*self.target_blocks.parameters(), *self.target_norm.parameters()]:
            p.requires_grad_(False)
        n = GRID[0] * GRID[1]
        self.decoder_embed = nn.Linear(768, 512)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 512))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, n + 1, 512), requires_grad=False)
        self.decoder_blocks = nn.ModuleList([Block(512, 16, 4.0, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
                                             for _ in range(decoder_depth)])
        self.decoder_norm = nn.LayerNorm(512, eps=1e-6)
        self.decoder_pred = nn.Linear(512, 768)
        self.offline_predictor = nn.Linear(GRID[0] * 768, GRID[0] * 768)
        nn.init.xavier_uniform_(self.offline_predictor.weight)
        nn.init.zeros_(self.offline_predictor.bias)

    def load_m2d(self, sd: dict) -> None:
        """The authors' checkpoint (one-channel 80 x 608 input) -> three views of 80 x 496: the patch filter is shared by the views."""
        mine, out = self.state_dict(), {}
        for k, v in sd.items():
            name = k if k.startswith(("target_", "decoder_", "mask_token")) else f"vit.{k}"
            if name not in mine:
                continue
            if k == "patch_embed.proj.weight" and v.shape[1] == 1:
                v = v.repeat(1, 3, 1, 1) / 3
            if k in ("pos_embed", "decoder_pos_embed") and v.shape[1] != mine[name].shape[1]:
                v = slice_pos(v)
            out[name] = v.float()
        missing = [k for k in mine if k not in out and not k.startswith("offline_predictor")]
        if missing:
            raise RuntimeError(f"the M2D checkpoint lacks {missing[:5]}")
        self.load_state_dict(out, strict=False)

    def teacher(self) -> nn.Module:
        """A frozen copy of the online encoder as it is now: the offline teacher when called at the start."""
        t = copy.deepcopy(self.vit).eval()
        for p in t.parameters():
            p.requires_grad_(False)
        return t

    def forward(self, x: torch.Tensor, offline: torch.Tensor):
        """x: noisy views [B, 3, 80, 496]; offline: the teacher's frame features of the clean views [B, T, F*768].
        -> (loss, M2D loss, offline loss, spread of the target features: near 0 would mean collapse)."""
        v = self.vit
        tokens = v.patch_embed(x) + v.pos_embed[:, 1:]
        b, n, d = tokens.shape
        ids = torch.rand(b, n, device=x.device).argsort(dim=1)
        keep = int(n * (1 - MASK_RATIO))
        restore = ids.argsort(dim=1)
        cls = (v.cls_token + v.pos_embed[:, :1]).expand(b, -1, -1)
        h = torch.cat([cls, gather(tokens, ids[:, :keep])], dim=1)
        for blk in v.blocks:
            h = blk(h)
        h = v.norm(h)                                               # [B, 1 + keep, 768]
        with torch.no_grad():                                       # the target network sees the hidden patches
            t = torch.cat([cls, gather(tokens, ids[:, keep:])], dim=1).detach()
            for blk in self.target_blocks:
                t = blk(t)
            target = self.target_norm(t)[:, 1:]
        e = self.decoder_embed(h)                                   # [B, 1 + keep, 512]
        hidden = torch.cat([e[:, 1:], self.mask_token.expand(b, n - keep, -1)], dim=1)       # seen first, then a mask token per hidden patch
        z = torch.cat([e[:, :1], gather(hidden, restore)], dim=1) + self.decoder_pos_embed    # back to grid order
        for blk in self.decoder_blocks:
            z = blk(z)
        pred = self.decoder_pred(self.decoder_norm(z))[:, 1:]        # [B, N, 768] in grid order
        loss_m2d = norm_mse(target, gather(pred, ids[:, keep:]))
        grid = gather(torch.cat([h[:, 1:], gather(pred, ids[:, keep:])], dim=1), restore)    # seen patches as encoded, hidden as predicted
        loss_off = norm_mse(offline, self.offline_predictor(to_frames(grid)))
        spread = F.normalize(target.float().mean(dim=1), dim=-1).std(dim=0).mean().detach()
        return loss_m2d + loss_off, loss_m2d.detach(), loss_off.detach(), spread

    @torch.no_grad()
    def update_target(self, tau: float) -> None:
        for t, o in zip([*self.target_blocks.parameters(), *self.target_norm.parameters()], [*self.vit.blocks.parameters(), *self.vit.norm.parameters()]):
            t.lerp_(o, 1 - tau)


def teacher_frames(teacher: nn.Module, views: torch.Tensor) -> torch.Tensor:
    return to_frames(teacher.forward_features(views)[:, 1:])


def schedule(p: float, peak: float) -> tuple[float, float]:
    """(learning rate, target decay) at progress p in [0, 1]: warm-up then half a cosine, as M2D; the decay rises linearly."""
    lr = peak * p / WARMUP if p < WARMUP else peak * 0.5 * (1 + math.cos(math.pi * (p - WARMUP) / (1 - WARMUP)))
    return lr, EMA[0] + (EMA[1] - EMA[0]) * min(p, 1.0)


def progress(step: int, steps: int, seconds: float, hours: float) -> float:
    """Whichever budget runs out first, steps or time: the schedule always finishes, however fast the GPU is."""
    return max(step / steps, seconds / (hours * 3600))


def param_groups(model: nn.Module) -> list[dict]:
    """As MAE / M2D: no weight decay for biases and norms."""
    decay, plain = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (plain if p.ndim == 1 or name.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": plain, "weight_decay": 0.0}]


def load_checkpoint(path: Path) -> dict:
    """The authors' full checkpoint keeps its arguments as an argparse.Namespace: allowed explicitly, nothing else is unpickled."""
    import argparse as ap
    try:
        torch.serialization.add_safe_globals([ap.Namespace])
    except AttributeError:
        pass
    return torch.load(path, map_location="cpu", weights_only=True)


def encoder_state(vit_module: nn.Module) -> dict:
    return {k: v.detach().float().cpu().clone() for k, v in vit_module.state_dict().items()}


# ---------- commands

def prepare(a) -> None:
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    corpus = build_corpus(a.root, a.work)
    noise = build_noise(a.root, a.work)
    mean, std = view_stats(a.work)
    hours = (corpus.assign(h=corpus.length / SAMPLE_RATE / 3600).groupby("dataset").h.sum()).round(2).to_dict()
    found = sorted((a.root / "m2d_full").rglob("checkpoint-*.pth")) if a.m2d is None else [a.m2d]
    if not found:
        raise FileNotFoundError("the full M2D checkpoint (cardio.download --set foundation)")
    sd = load_checkpoint(found[0])["model"]
    torch.save({"model": {k: v for k, v in sd.items()}, "source": found[0].parent.name}, a.work / "init.pt")
    (a.out / "audioset").mkdir(exist_ok=True)       # the control: the same starting network without heart sounds, for cardio.train
    online = {k: v for k, v in sd.items() if not k.startswith(("target_", "decoder_", "mask_token"))}
    torch.save({"model": online, "source": found[0].parent.name}, a.out / "audioset" / "encoder.pth")
    info = {"hours": hours, "recordings": corpus.groupby("dataset").size().to_dict(), "noise": noise.groupby("part").size().to_dict(),
            "view_mean": mean, "view_std": std, "source": found[0].parent.name}
    for folder in (a.work, a.out):
        (folder / "prep.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def train(a) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    info = json.loads((a.work / "prep.json").read_text())
    corpus, views = Corpus(a.work), Views(info["view_mean"], info["view_std"]).to(device)
    duo = Duo(a.depth, a.decoder_depth)
    duo.load_m2d(torch.load(a.work / "init.pt", map_location="cpu", weights_only=True)["model"])
    teacher = duo.teacher().to(device)                             # frozen: what the network knew before the heart sounds
    duo.to(device)
    peak = BLR * a.batch / 256
    opt = torch.optim.AdamW(param_groups(duo), lr=peak, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    step, seconds, ck = 0, 0.0, a.out / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location=device, weights_only=True)
        duo.load_state_dict(s["duo"])
        opt.load_state_dict(s["opt"])
        scaler.load_state_dict(s["scaler"])
        step, seconds = s["step"], s["seconds"]
        print(f"resume at step {step}, {seconds / 3600:.2f} h", flush=True)
    rng = np.random.default_rng((a.seed, step))
    torch.manual_seed(a.seed + step)
    log, last_save, t_log = [], time.time(), time.time()
    sums = np.zeros(4)
    duo.train()
    while (p := progress(step, a.steps, seconds, a.hours)) < 1:
        t0 = time.time()
        lr, tau = schedule(p, peak)
        for g in opt.param_groups:
            g["lr"] = lr
        clean, noise, eta = (torch.from_numpy(v).to(device, non_blocking=True) for v in corpus.batch(a.batch, rng))
        clean_v, noisy_v = views(clean), views(mix(clean, noise, eta))
        with torch.autocast(device.type, enabled=amp):
            with torch.no_grad():
                offline = teacher_frames(teacher, clean_v)
            loss, l_m2d, l_off, spread = duo(noisy_v, offline)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is not finite at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(duo.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()
        duo.update_target(tau)
        step += 1
        seconds += time.time() - t0
        sums += [float(loss.detach()), float(l_m2d), float(l_off), float(spread)]
        if step % a.log_every == 0:
            n = a.log_every
            row = {"step": step, "progress": round(p, 4), "hours": round(seconds / 3600, 3), "lr": lr, "tau": tau, "loss": sums[0] / n,
                   "m2d": sums[1] / n, "offline": sums[2] / n, "spread": sums[3] / n, "s_per_step": (time.time() - t_log) / n}
            log.append(row)
            print(" ".join(f"{k} {v:.5g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
            sums[:], t_log = 0, time.time()
        if time.time() - last_save > a.save_minutes * 60:
            save(ck, duo, opt, scaler, step, seconds)
            log, last_save = write_log(a.out / "loss.csv", log), time.time()
    write_log(a.out / "loss.csv", log)
    (a.out / "heart").mkdir(parents=True, exist_ok=True)
    torch.save({"model": encoder_state(duo.vit), "view_mean": info["view_mean"], "view_std": info["view_std"], "steps": step,
                "hours": seconds / 3600, "source": f"{info['source']} + M2D-X on heart sounds"}, a.out / "heart" / "encoder.pth")
    (a.out / "done.json").write_text(json.dumps({"steps": step, "hours": round(seconds / 3600, 3), "batch": a.batch, "peak_lr": peak,
                                                "samples": step * a.batch, **{k: info[k] for k in ("hours", "recordings", "noise")}}, indent=1))
    ck.unlink(missing_ok=True)
    print(f"done: {step} steps, {seconds / 3600:.2f} h", flush=True)


def write_log(path: Path, rows: list[dict]) -> list:
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    return []


def save(path: Path, duo, opt, scaler, step: int, seconds: float) -> None:
    """The teacher is not saved: it is the starting network, rebuilt from init.pt."""
    tmp = path.with_suffix(".tmp")
    torch.save({"duo": duo.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step, "seconds": seconds}, tmp)
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--root", type=Path, default=Path("data"))
    q.add_argument("--work", type=Path, required=True, help="corpus, noise and the starting checkpoint (large, not results)")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--m2d", type=Path, help="the full M2D checkpoint; default: <root>/m2d_full")
    t = sub.add_parser("train")
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--hours", type=float, default=5.0, help="time budget: the schedule ends with it")
    t.add_argument("--steps", type=int, default=47000, help="step budget: the authors' 600 epochs of 10k samples at 128")
    t.add_argument("--batch", type=int, default=BATCH)
    t.add_argument("--depth", type=int, default=12, help="smaller only in tests")
    t.add_argument("--decoder-depth", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--save-minutes", type=float, default=20)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    prepare(a) if a.command == "prepare" else train(a)


if __name__ == "__main__":
    main()
