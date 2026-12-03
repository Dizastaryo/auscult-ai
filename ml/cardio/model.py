"""Compact on-device network. Input: conditioned waveform [B, WINDOW]; level normalisation and log-mel are part of the graph."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import BAND_HZ, SAMPLE_RATE


def mel_filters(n_mels: int, n_fft: int) -> np.ndarray:
    def to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    freqs = np.linspace(0, SAMPLE_RATE / 2, n_fft // 2 + 1)
    edges = to_hz(np.linspace(to_mel(BAND_HZ[0]), to_mel(BAND_HZ[1]), n_mels + 2))
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    fb = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return (fb / np.maximum(fb.sum(1, keepdims=True), 1e-9)).astype(np.float32)


class LogMel(nn.Module):
    """STFT as a fixed convolution: exports to ONNX without custom operators, so phone and Python agree."""

    def __init__(self, n_mels: int = 40, win: int = 128, hop: int = 32, n_fft: int = 512):
        super().__init__()
        t = np.arange(win)
        k = np.arange(n_fft // 2 + 1)[:, None]
        w = np.hanning(win + 1)[:-1]
        basis = np.concatenate([np.cos(2 * math.pi * k * t / n_fft) * w, -np.sin(2 * math.pi * k * t / n_fft) * w])
        self.register_buffer("basis", torch.tensor(basis[:, None], dtype=torch.float32), persistent=False)
        self.register_buffer("fb", torch.tensor(mel_filters(n_mels, n_fft))[None], persistent=False)
        self.hop, self.n_bins = hop, n_fft // 2 + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=1, keepdim=True)
        x = x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + 1e-12)
        s = F.conv1d(x[:, None], self.basis, stride=self.hop)
        power = s[:, :self.n_bins] ** 2 + s[:, self.n_bins:] ** 2
        return torch.log(torch.matmul(self.fb, power) + 1e-4)


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, drop: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False), nn.BatchNorm2d(c_in), nn.ReLU(),
            nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, 1, 1, groups=c_out, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.Dropout2d(drop))
        if stride == 1 and c_in == c_out:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class CardioNet(nn.Module):
    """Outputs: murmur logits [B,3], abnormal-outcome logit [B], attention over time [B,T] (used for explanation in the UI)."""

    def __init__(self, width: int = 32, drop: float = 0.1, spec_augment: bool = True):
        super().__init__()
        self.frontend = LogMel()
        self.norm = nn.BatchNorm2d(1)
        self.spec_augment = spec_augment
        w = width
        self.stem = nn.Sequential(nn.Conv2d(1, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.blocks = nn.Sequential(Block(w, w, 1, drop), Block(w, 2 * w, 2, drop), Block(2 * w, 4 * w, 2, drop), Block(4 * w, 4 * w, 1, drop))
        c = 4 * w
        self.attn = nn.Conv1d(c, 1, 1)
        self.drop = nn.Dropout(0.3)
        self.murmur = nn.Linear(2 * c, 3)
        self.abnormal = nn.Linear(2 * c, 1)

    @staticmethod
    def _mask(m: torch.Tensor) -> torch.Tensor:
        m = m.clone()
        for dim, width in ((2, 6), (3, 30)):
            n = int(torch.randint(1, width, ()))
            s = int(torch.randint(0, m.shape[dim] - n, ()))
            m.narrow(dim, s, n).fill_(0)
        return m

    def forward(self, x: torch.Tensor):
        with torch.autocast(x.device.type, enabled=False):  # squared magnitudes overflow in fp16
            m = self.frontend(x.float())
        m = self.norm(m[:, None])
        if self.training and self.spec_augment:
            m = self._mask(m)
        h = self.blocks(self.stem(m)).mean(dim=2)           # [B, C, T]
        a = torch.softmax(self.attn(h), dim=2)
        pooled = self.drop(torch.cat([(h * a).sum(2), h.amax(2)], dim=1))
        return self.murmur(pooled), self.abnormal(pooled)[:, 0], a[:, 0]


class Ensemble(nn.Module):
    """Deployable unit: averages calibrated probabilities of the fold models."""

    def __init__(self, models: list[nn.Module], temperature: float = 1.0):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.register_buffer("temperature", torch.tensor(float(temperature)))

    def forward(self, x: torch.Tensor):
        outs = [m(x) for m in self.models]
        murmur = torch.stack([torch.softmax(o[0] / self.temperature, 1) for o in outs]).mean(0)
        abnormal = torch.stack([torch.sigmoid(o[1]) for o in outs]).mean(0)
        return murmur, abnormal, torch.stack([o[2] for o in outs]).mean(0)
