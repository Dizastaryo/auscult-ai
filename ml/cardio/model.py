"""Networks. Input: conditioned waveform windows [B, WINDOW]; everything else (levels, spectrograms) is inside the graph."""
import math
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import BAND_HZ, SAMPLE_RATE, TYPES

N_FFT = 512
WINDOWS = (64, 128, 256)    # 32 / 64 / 128 ms: clicks and beat edges ... pitch of a murmur
FRAME_HOP = 20              # 10 ms
EF_STEPS = (0.40, 0.50, 0.55, 0.60, 0.65)       # ordered questions of the adult model


def mel_filters(n_mels: int) -> np.ndarray:
    def to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    freqs = np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    edges = to_hz(np.linspace(to_mel(BAND_HZ[0]), to_mel(BAND_HZ[1]), n_mels + 2))
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    fb = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return (fb / np.maximum(fb.sum(1, keepdims=True), 1e-9)).astype(np.float32)


class Frontend(nn.Module):
    """Three log-mel views as image channels. STFT is a fixed convolution: no custom operators, so phone and Python agree.

    0: 32 ms view, 1: 128 ms view - both relative to the window's mean power with a soft floor at -50 dB (hides recorder noise floors)
    2: 64 ms view, every frequency normalised over time - a constant sensor response cancels out exactly
    """

    def __init__(self, n_mels: int = 64):
        super().__init__()
        k = np.arange(N_FFT // 2 + 1)[:, None]
        for win in WINDOWS:
            t, w = np.arange(win), np.hanning(win + 1)[:-1]
            b = np.concatenate([np.cos(2 * math.pi * k * t / N_FFT) * w, -np.sin(2 * math.pi * k * t / N_FFT) * w]) / np.sqrt((w ** 2).sum())
            self.register_buffer(f"basis{win}", torch.tensor(b[:, None], dtype=torch.float32), persistent=False)
        self.register_buffer("fb", torch.tensor(mel_filters(n_mels))[None], persistent=False)
        self.n_bins = N_FFT // 2 + 1

    fast = False      # inference on a server: the same spectrum through an FFT, several times faster on a CPU than the convolution

    def power(self, x: torch.Tensor, win: int) -> torch.Tensor:
        if self.fast and not self.training:
            return self.power_fft(x, win)
        s = F.conv1d(x[:, None], getattr(self, f"basis{win}"), stride=FRAME_HOP, padding=win // 2)
        return torch.matmul(self.fb, s[:, :self.n_bins] ** 2 + s[:, self.n_bins:] ** 2)

    def power_fft(self, x: torch.Tensor, win: int) -> torch.Tensor:
        """Exactly the convolution's sum over a frame of x[t] w[t] exp(-2 pi i k t / N_FFT), computed by rfft: equal up to rounding."""
        frames = F.pad(x, (win // 2, win // 2)).unfold(1, win, FRAME_HOP)                 # [B, frames, win]
        w = torch.hann_window(win, periodic=True, dtype=x.dtype, device=x.device)
        spec = torch.fft.rfft(frames * w, n=N_FFT, dim=-1) / torch.sqrt((w * w).sum())  # [B, frames, bins]
        return torch.matmul(self.fb, (spec.real ** 2 + spec.imag ** 2).transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=1, keepdim=True)
        x = x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + 1e-12)
        views = []
        for win in WINDOWS:
            p = self.power(x, win)[:, :, :x.shape[1] // FRAME_HOP]
            views.append(torch.log10(p / (p.mean(dim=(1, 2), keepdim=True) + 1e-12) + 1e-5) / 2)
        mid = views[1] - views[1].mean(dim=2, keepdim=True)
        mid = mid / torch.sqrt((mid * mid).mean(dim=2, keepdim=True) + 0.05)
        return torch.stack([views[0], views[2], mid], dim=1)        # [B, 3, mel, T]


def freq_mixstyle(x: torch.Tensor, alpha: float = 0.3, p: float = 0.5) -> torch.Tensor:
    """Exchange per-frequency statistics between recordings of a batch: the same heart, as if recorded by another device."""
    if torch.rand(()) > p:
        return x
    mu, sd = x.mean(dim=(1, 3), keepdim=True), x.std(dim=(1, 3), keepdim=True) + 1e-5
    lam = torch.distributions.Beta(alpha, alpha).sample((len(x), 1, 1, 1)).to(x.device)
    perm = torch.randperm(len(x), device=x.device)
    return (x - mu) / sd * (lam * sd + (1 - lam) * sd[perm]) + lam * mu + (1 - lam) * mu[perm]


def spec_mask(x: torch.Tensor) -> torch.Tensor:
    x, mean = x.clone(), float(x.mean())
    for dim, width in ((2, 10), (3, 60)):
        n = int(torch.randint(1, width, ()))
        s = int(torch.randint(0, x.shape[dim] - n, ()))
        x.narrow(dim, s, n).fill_(mean)
    return x


def slaney_filters(n_mels: int = 80, sr: int = 16000, n_fft: int = 400, lo: float = 50, hi: float = 8000) -> np.ndarray:
    """The filter bank M2D was pretrained with; only bins up to 1 kHz (the first 26) exist in a 2 kHz signal."""
    def to_mel(f):
        f = np.asarray(f, dtype=float)
        return np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1) / 1000) * 27 / np.log(6.4))

    def to_hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))

    edges = to_hz(np.linspace(to_mel(lo), to_mel(hi), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    a, b, c = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    fb = np.maximum(0, np.minimum((freqs - a) / (b - a), (c - freqs) / (c - b))) * 2 / (c - a)
    return fb.astype(np.float32)


class NativeFrontend(nn.Module):
    """Log-mel exactly as M2D saw it in pretraining (16 kHz, 25 ms, 80 bands 50-8000 Hz). A heart fills only the lowest third of the image."""

    def __init__(self):
        super().__init__()
        t, k, w = np.arange(50), np.arange(26)[:, None], np.hanning(51)[:-1]
        b = np.concatenate([np.cos(2 * math.pi * k * t / 50) * w, -np.sin(2 * math.pi * k * t / 50) * w])
        self.register_buffer("basis", torch.tensor(b[:, None], dtype=torch.float32), persistent=False)
        self.register_buffer("fb", torch.tensor(slaney_filters()[:, :26])[None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=1, keepdim=True)
        x = 0.05 * x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + 1e-12)
        s = F.conv1d(x[:, None], self.basis, stride=FRAME_HOP, padding=25)[:, :, :x.shape[1] // FRAME_HOP]
        p = 64 * torch.matmul(self.fb, s[:, :26] ** 2 + s[:, 26:] ** 2)     # 64: an 8 times longer window in samples at 16 kHz
        return ((torch.log(p + 1.19e-7) + 7.1) / 4.2)[:, None]


class M2D(nn.Module):
    """M2D ViT-Base encoder -> feature map [B, 768, 5, T]. "@n" in the name limits the depth (tests only)."""

    def __init__(self, channels: int, depth: int, weights: Path | None):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer
        self.vit = VisionTransformer(img_size=(80, 496), patch_size=16, in_chans=channels, embed_dim=768, depth=depth, num_heads=12, num_classes=0,
                                     global_pool="", drop_path_rate=0.1 if depth > 1 else 0.0, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        if weights:
            self.load(weights, channels)

    def load(self, weights: Path, channels: int) -> None:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        sd = {k: v.float() for k, v in sd.get("model", sd).items() if k in self.vit.state_dict() or k == "pos_embed"}
        w = sd["patch_embed.proj.weight"]
        if w.shape[1] != channels:                                     # AudioSet weights: one channel, shared by our three views
            if w.shape[1] != 1:
                raise RuntimeError(f"M2D weights for {w.shape[1]} input channels, the network has {channels}")
            sd["patch_embed.proj.weight"] = w.repeat(1, channels, 1, 1) / channels
        pos = sd["pos_embed"]                                          # 1 + 5 x 38 positions -> the first 31 time steps
        sd["pos_embed"] = torch.cat([pos[:, :1], pos[:, 1:].reshape(1, 5, -1, 768)[:, :, :31].reshape(1, 155, 768)], dim=1)
        missing = self.vit.load_state_dict(sd, strict=False).missing_keys
        if missing:
            raise RuntimeError(f"M2D weights do not fit: {missing[:5]}")

    def forward(self, x):
        t = self.vit.forward_features(x[:, :, :, :496])[:, 1:]
        return t.transpose(1, 2).reshape(len(x), 768, 5, 31)


def m2d_weights() -> Path:
    """The first checkpoint under $M2D_WEIGHTS: the AudioSet M2D, or the heart-sound one of cardio.foundation (three channels)."""
    folder = os.environ.get("M2D_WEIGHTS")
    found = sorted(Path(folder).rglob("*.pth")) if folder else []
    if not found:
        raise FileNotFoundError("set M2D_WEIGHTS to the folder with the downloaded checkpoint")
    return found[0]


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False), nn.BatchNorm2d(c_in), nn.ReLU(),
            nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, 1, 1, groups=c_out, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.Dropout2d(0.1))
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class TimmFeatures(nn.Module):
    """Feature maps only: some architectures put a wider layer behind the global pooling, which is not wanted here."""

    def __init__(self, name: str, pretrained: bool):
        super().__init__()
        import timm
        self.net = timm.create_model(name, pretrained=pretrained, in_chans=3, num_classes=0, global_pool="", drop_path_rate=0.1)

    def forward(self, x):
        return self.net.forward_features(x)


def make_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """"cnn<width>" - small network from scratch (baseline); "m2d" - M2D with its own spectrogram; "m2d-zoom" - M2D looking at our three views;
    anything else - a timm model with ImageNet weights."""
    if name.startswith("m2d"):
        base, _, depth = name.partition("@")
        return M2D(1 if base == "m2d" else 3, int(depth or 12), m2d_weights() if pretrained else None), 768
    if name.startswith("cnn"):
        w = int(name[3:])
        return nn.Sequential(nn.Conv2d(3, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                             Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1), Block(4 * w, 8 * w, 2)), 8 * w
    m = TimmFeatures(name, pretrained)
    return m, m.net.num_features


class Encoder(nn.Module):
    """Waveform window -> feature vector [B, 2C] and attention over time [B, T]."""

    def __init__(self, backbone: str, pretrained: bool):
        super().__init__()
        self.name = backbone
        native = backbone.partition("@")[0] == "m2d"
        self.frontend = NativeFrontend() if native else Frontend(80 if backbone.startswith("m2d") else 64)
        self.norm = nn.Identity() if native else nn.BatchNorm2d(3)
        self.backbone, c = make_backbone(backbone, pretrained)
        self.attn = nn.Conv1d(c, 1, 1)
        self.drop = nn.Dropout(0.3)
        self.width = 2 * c

    def features(self, x: torch.Tensor):
        with torch.autocast(x.device.type, enabled=False):  # squared magnitudes overflow in fp16
            m = self.frontend(x.float())
        if self.training:
            m = spec_mask(freq_mixstyle(m))
        h = self.backbone(self.norm(m)).mean(dim=2)         # [B, C, T]
        a = torch.softmax(self.attn(h), dim=2)
        return self.drop(torch.cat([(h * a).sum(2), h.amax(2)], dim=1)), a[:, 0]


class AdultNet(Encoder):
    """Per window: five ordered logits (EF <= 40, 50, 55, 60, 65%) and the standardised EF [B,6]; attention [B,T]."""

    def __init__(self, backbone: str = "cnn24", pretrained: bool = False):
        super().__init__(backbone, pretrained)
        self.ef = nn.Linear(self.width, len(EF_STEPS) + 1)

    def forward(self, x: torch.Tensor):
        z, a = self.features(x)
        return self.ef(z), a

    def bag(self, x: torch.Tensor):
        """x [B, K, WINDOW] -> [B, 6]. Pump function changes every point alike, so points are averaged."""
        b, k = x.shape[:2]
        return self(x.reshape(b * k, -1))[0].reshape(b, k, -1).mean(1)


class HeartNet(Encoder):
    """Per window: pathology logit [B], murmur logits [B,3] (auxiliary sign), defect type logits [B,3], attention over time [B,T] (explanation)."""

    def __init__(self, backbone: str = "cnn24", pretrained: bool = False):
        super().__init__(backbone, pretrained)
        c = self.width // 2
        self.pathology = nn.Linear(2 * c, 1)
        self.murmur = nn.Linear(2 * c, 3)
        self.defect = nn.Linear(2 * c, len(TYPES))      # not "type": that would hide nn.Module.type
        self.rho = nn.Parameter(torch.tensor(1.5))      # sharpness of pooling over a patient's recordings

    @property
    def sharpness(self) -> torch.Tensor:
        return F.softplus(self.rho) + 0.1

    def forward(self, x: torch.Tensor):
        z, a = self.features(x)
        return self.pathology(z)[:, 0], self.murmur(z), self.defect(z), a

    def bag(self, x: torch.Tensor):
        """x [B, K, WINDOW] -> patient logit [B], per-crop murmur logits [B, K, 3], patient type logits [B, 3]."""
        b, k = x.shape[:2]
        z, murmur, kind, _ = self(x.reshape(b * k, -1))
        return pool(z.reshape(b, k), self.sharpness), murmur.reshape(b, k, 3), kind.reshape(b, k, -1).mean(1)


def pool(z: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Log-mean-exp: between the average and the loudest recording, as a doctor listens to four points."""
    z = z.float()
    return (torch.logsumexp(r * z, dim=1) - math.log(z.shape[1])) / r
