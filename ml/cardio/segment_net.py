"""SegNet: a network that says, every 10 ms, which part of the heart cycle sounds (S1, systole, S2, diastole) and whether a murmur sounds
there. Its posteriors go to the semi-Markov decoder of cardio.segment.

The idea of McDonald et al. (PLOS Digit Health 2024, the winner of the PhysioNet 2022 challenge): murmur frames are a fifth kind of
evidence learnt next to the four states, with labels made from the cardiologists' timing (holosystolic = all of systole, early = its first
half, mid = its middle half, late = its second half), only at the points where the murmur was heard. Ours differs: the network reads our
three log-mel views (cardio.model.Frontend, robust to the device) through a convolutional stack and a bidirectional GRU; the murmur is a
separate per-frame probability, not a competing state, so a murmur never hides the part of the cycle it sounds in; and the decoder adapts
its durations to irregular rhythms.

    python -m cardio.segment_net --root data --out runs/segnet --folds 0 1 2 3 4
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from . import segment as sg
from .config import SAMPLE_RATE
from .dsp import load
from .model import Frontend, freq_mixstyle, spec_mask

CROP_SEC = 6.0
CROP = int(CROP_SEC * SAMPLE_RATE)
HOP = SAMPLE_RATE // sg.FPS                  # samples per frame


class SegNet(nn.Module):
    def __init__(self, width: int = 48, hidden: int = 64):
        super().__init__()
        self.frontend = Frontend(64)
        self.norm = nn.BatchNorm2d(3)

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, (5, 3), padding=(2, 1), bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                                 nn.Conv2d(c_out, c_out, (3, 3), padding=(1, 1), bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                                 nn.MaxPool2d((2, 1)))
        self.conv = nn.Sequential(block(3, width), block(width, width), block(width, 2 * width))     # 64 mel bands -> 8
        self.squeeze = nn.Sequential(nn.Conv2d(2 * width, 2 * width, (8, 1), bias=False), nn.BatchNorm2d(2 * width), nn.ReLU())
        self.gru = nn.GRU(2 * width, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.drop = nn.Dropout(0.2)
        self.states = nn.Linear(2 * hidden, 4)
        self.murmur = nn.Linear(2 * hidden, 1)

    def forward(self, x: torch.Tensor):
        """x [B, samples] at 2 kHz -> state logits [B, T, 4], murmur logits [B, T] (T = samples / 20)."""
        with torch.autocast(x.device.type, enabled=False):
            m = self.frontend(x.float())
        if self.training:
            m = spec_mask(freq_mixstyle(m))
        h = self.squeeze(self.conv(self.norm(m)))[:, :, 0].transpose(1, 2)        # [B, T, C]
        h = self.drop(self.gru(h)[0])
        return self.states(h), self.murmur(h)[..., 0]


# ---------- labels

def circor_folder(root: Path) -> Path:
    found = sorted(p for p in root.rglob("training_data") if (p / "2530_AV.wav").exists() or any(p.glob("*.tsv")))
    if not found:
        raise FileNotFoundError("CirCor training_data not found under " + str(root))
    return found[0]


def circor_patients(folder: Path) -> pd.DataFrame:
    return pd.read_csv(folder.parent / "training_data.csv").set_index("Patient ID")


TIMING = {"Holosystolic": (0.0, 1.0), "Early-systolic": (0.0, 0.5), "Mid-systolic": (0.25, 0.75), "Late-systolic": (0.5, 1.0)}


def murmur_frames(states: np.ndarray, patient: pd.Series, location: str) -> np.ndarray:
    """Per frame: 1 where the cardiologists' murmur sounds, 0 where it does not, IGNORE where nobody can tell."""
    out = np.full(len(states), sg.IGNORE, dtype=np.int8)
    annotated = states != sg.IGNORE
    if patient["Murmur"] == "Unknown":
        return out
    out[annotated] = 0
    heard_here = patient["Murmur"] == "Present" and location in str(patient["Murmur locations"]).split("+")
    if not heard_here:
        return out
    if isinstance(patient["Diastolic murmur timing"], str) and patient["Diastolic murmur timing"] != "nan":
        out[states == sg.DIA] = sg.IGNORE                    # a diastolic murmur: its place is not drawn
    span = TIMING.get(str(patient["Systolic murmur timing"]))
    for s, idx in sg.runs(states):
        if s != sg.SYS:
            continue
        if span is None:
            out[idx] = sg.IGNORE                             # heard, but the timing was not given
        else:
            a, b = int(round(span[0] * len(idx))), int(round(span[1] * len(idx)))
            out[idx[a:b]] = 1
    return out


def recordings(root: Path, folds: set[str] | None = None) -> pd.DataFrame:
    """CirCor recordings of the development people (never the locked test), with their fold."""
    m = pd.read_csv(root / "manifest.csv", dtype={"fold": str}, keep_default_na=False)
    m = m[(m.dataset == "circor") & (m.fold != "test")]
    if folds is not None:
        m = m[m.fold.isin(folds)]
    folder = circor_folder(root)
    m = m.assign(wav=[folder / (r.split("/", 1)[1] + ".wav") for r in m.rec_id])
    return m[[w.exists() for w in m.wav]].reset_index(drop=True)


def physionet_items(root: Path) -> pd.DataFrame:
    """PhysioNet 2016 recordings that have a hand-corrected annotation (training-a ... training-f), found by name under root."""
    wavs = {w.stem: w for w in root.rglob("*.wav") if re.fullmatch(r"[a-f]\d{4,5}", w.stem)}
    rows = []
    for mat in sorted(root.rglob("*_StateAns.mat")):
        rec = mat.name.replace("_StateAns.mat", "")
        path = str(mat).replace("\\", "/")
        if rec in wavs and ("hand_corrected" in path or "physionet2016_segmentation" in path):
            rows.append({"rec_id": f"physionet/{rec}", "group": rec, "fold": f"training-{rec[0]}", "wav": wavs[rec], "labels": mat})
    return pd.DataFrame(rows).drop_duplicates("rec_id")


def load_physionet(row) -> dict:
    """An adult PhysioNet recording with its hand-corrected cycle; nobody described murmurs there, so they are not learnt from it."""
    x = load(row.wav)
    n = len(x) // HOP
    states = sg.physionet_labels(Path(row.labels), n)
    return {"rec_id": row.rec_id, "x": x[:n * HOP], "states": states, "murmur": np.full(n, sg.IGNORE, dtype=np.int8), "adult": True}


def load_item(row, patients: pd.DataFrame) -> dict:
    x = load(row.wav)
    n = len(x) // HOP
    states = sg.circor_labels(row.wav.with_suffix(".tsv"), n)
    pid = int(str(row.rec_id).split("/")[1].split("_")[0])
    location = str(row.rec_id).split("_")[1]
    return {"rec_id": row.rec_id, "x": x[:n * HOP], "states": states, "murmur": murmur_frames(states, patients.loc[pid], location)}


# ---------- training

CHILD_SHARE = 0.6           # of the crops: children first (murmurs are described for them), adults' cycles beside


def crops(items: list[dict], n: int, rng: np.random.Generator):
    """n crops of CROP_SEC, each from a random recording (children CHILD_SHARE of the time when adults are there too), placed where at
    least half of the frames are annotated."""
    xs, ys, ms = [], [], []
    frames = CROP // HOP
    adults = [it for it in items if it.get("adult")]
    children = [it for it in items if not it.get("adult")]
    while len(xs) < n:
        pool = adults if adults and (not children or rng.random() > CHILD_SHARE) else children
        it = pool[rng.integers(len(pool))]
        T = len(it["states"])
        if T < frames:
            continue
        for _ in range(8):
            a = int(rng.integers(0, T - frames + 1))
            if (it["states"][a:a + frames] != sg.IGNORE).mean() >= 0.5:
                break
        x = it["x"][a * HOP:(a + frames) * HOP] * float(np.exp(rng.normal(0, 0.3)))
        xs.append(x)
        ys.append(it["states"][a:a + frames])
        ms.append(it["murmur"][a:a + frames])
    return (torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(np.stack(ys), dtype=torch.long),
            torch.tensor(np.stack(ms), dtype=torch.float32))


def loss_fn(states_logit, murmur_logit, y, m, state_weight):
    t = min(states_logit.shape[1], y.shape[1])
    s, y, ml, m = states_logit[:, :t], y[:, :t], murmur_logit[:, :t], m[:, :t]
    ce = F.cross_entropy(s.reshape(-1, 4), y.reshape(-1).clamp(min=-100).masked_fill(y.reshape(-1) < 0, -100), weight=state_weight,
                         ignore_index=-100)
    known = m >= 0
    bce = F.binary_cross_entropy_with_logits(ml[known], m[known], pos_weight=torch.tensor(4.0, device=m.device)) if known.any() else s.sum() * 0
    return ce + 0.5 * bce


@torch.no_grad()
def posteriors(model: SegNet, x: np.ndarray, device, chunk_sec: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Whole recording -> state probabilities [T, 4], murmur probability [T]; long recordings in overlapping chunks."""
    model.eval()
    n = len(x) // HOP
    chunk, pad = int(chunk_sec * sg.FPS), 200
    post, mur = np.zeros((n, 4), np.float32), np.zeros(n, np.float32)
    for a in range(0, n, chunk):
        lo, hi = max(0, a - pad), min(n, a + chunk + pad)
        seg = torch.tensor(x[lo * HOP:hi * HOP], dtype=torch.float32, device=device)[None]
        s, m = model(seg)
        s, m = torch.softmax(s[0], -1).cpu().numpy(), torch.sigmoid(m[0]).cpu().numpy()
        take = slice(a - lo, a - lo + min(chunk, n - a))
        post[a:a + min(chunk, n - a)] = s[take][:min(chunk, n - a)]
        mur[a:a + min(chunk, n - a)] = m[take][:min(chunk, n - a)]
    return post, mur


def train_fold(items: list[dict], held: list[dict], fold: str, out: Path, device, epochs: int, steps: int, batch: int) -> None:
    folder = out / f"fold{fold}"
    if (folder / "oof.npz").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(fold) if fold.isdigit() else 0)
    rng = np.random.default_rng(int(fold) if fold.isdigit() else 0)
    model = SegNet().to(device)
    counts = np.bincount(np.concatenate([it["states"][it["states"] >= 0] for it in items]), minlength=4)
    weight = torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    total = epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        run = 0.0
        for _ in range(steps):
            x, y, m = (t.to(device) for t in crops(items, batch, rng))
            s, ml = model(x)
            loss = loss_fn(s, ml, y, m, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            run += float(loss)
        print(f"fold {fold} epoch {epoch + 1}/{epochs} loss {run / steps:.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save(model.state_dict(), folder / "model.pt")
    oof = {}
    for it in held:
        p, m = posteriors(model, it["x"], device)
        oof[it["rec_id"].replace("/", "__")] = np.concatenate([p, m[:, None]], axis=1).astype(np.float16)
    np.savez_compressed(folder / "oof.npz", **oof)
    (folder / "done.json").write_text(json.dumps({"epochs": epochs, "steps": steps, "batch": batch, "seconds": time.time() - t0}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/segnet"))
    ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--physionet-train", nargs="*", default=["a", "c", "d", "e"],
                    help="PhysioNet 2016 parts whose adult cycles are learnt from; the others (b, f) stay an external test")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec = recordings(a.root)
    folder = circor_folder(a.root)
    patients = circor_patients(folder)
    items = {r.rec_id: load_item(r, patients) for r in rec.itertuples()}
    physio = physionet_items(a.root)
    adults = [load_physionet(r) for r in physio.itertuples() if r.rec_id.split("/")[1][0] in a.physionet_train] if len(physio) else []
    print(f"children's recordings {len(items)}, adults' recordings {len(adults)}", flush=True)
    for fold in a.folds:
        train = [items[r] for r in rec.rec_id[rec.fold != fold]] + adults
        held = [items[r] for r in rec.rec_id[rec.fold == fold]]
        train_fold(train, held, fold, a.out, device, a.epochs, a.steps, a.batch)


if __name__ == "__main__":
    main()
