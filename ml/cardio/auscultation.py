"""What a doctor hears beyond "signs or not", for the server: the beats of each recording (pulse, how regular) and, when a child has a
murmur, how loud it is against the heart tones. Loudness is the description that holds up out of fold (Levine III/VI and above against
I-II/VI: UMS 0.83 on the experts' cycles); it matters clinically: loud murmurs are more often pathological, soft ones often innocent.

Files in models/auscultation (python -m cardio.auscultation --export models/auscultation):
  segmentation.pkl   the frame model of the heart cycle: the logistic baseline of cardio.segment
  segnet/fold*/model.pt   SegNet's five fold networks (segmentation notebook): used instead of the baseline when present
  loudness.pkl       the logistic map from the measured murmur (cardio.murmur, fused over the points) to "loud"
  metrics.json       how good both are, out of fold
"""
import argparse
import json
import os
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import murmur as mm
from . import segment as sg


class SegNetEnsemble:
    """SegNet's fold networks together: the mean of their state and murmur probabilities."""

    def __init__(self, nets, device: str = "cpu"):
        self.nets, self.device = nets, device

    @classmethod
    def load(cls, paths: list[Path], device: str = "cpu") -> "SegNetEnsemble":
        import torch
        from .segment_net import SegNet
        nets = []
        for w in paths:
            m = SegNet()
            m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
            nets.append(m.to(device).eval())
        return cls(nets, device)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from .segment_net import posteriors
        out = [posteriors(m, x, torch.device(self.device)) for m in self.nets]
        return np.mean([o[0] for o in out], axis=0), np.mean([o[1] for o in out], axis=0)


def fuse(vectors: list[np.ndarray]) -> np.ndarray | None:
    """The loudest recording's measurements (by murmur energy against the tones) and their mean over all recordings: what a
    cardiologist takes from listening to every point (the same as murmur_eval.fused)."""
    vs = [v for v in vectors if v is not None and np.isfinite(v).all()]
    if not vs:
        return None
    m = np.stack(vs)
    top = m[int(np.argmax(m[:, mm.NAMES.index("vs_tones_db")]))]
    return np.concatenate([top, m.mean(0)])


@dataclass
class Auscultation:
    seg: object
    loudness: object | None
    metrics: dict
    name: str = "auscultation"

    @classmethod
    def load(cls, folder: Path) -> "Auscultation | None":
        # one network by default: every reported number (CirCor out of fold, PhysioNet b/f) is that of a single fold network, and five
        # cost five times the time on a CPU; HEARTAPI_SEGNETS asks for more
        nets = sorted(folder.glob("segnet/fold*/model.pt"))[:int(os.environ.get("HEARTAPI_SEGNETS", "1"))]
        if nets:
            seg = SegNetEnsemble.load(nets)
        elif (folder / "segmentation.pkl").exists():
            with open(folder / "segmentation.pkl", "rb") as f:
                seg = pickle.load(f)
        else:
            return None
        loud = None
        if (folder / "loudness.pkl").exists():
            with open(folder / "loudness.pkl", "rb") as f:
                loud = pickle.load(f)
        metrics = json.loads((folder / "metrics.json").read_text()) if (folder / "metrics.json").exists() else {}
        return cls(seg, loud, metrics)

    def __call__(self, signals: dict[str, np.ndarray], child: bool) -> dict:
        """signals: conditioned 2 kHz recordings of one person -> pulse, regularity, beats and (children) the murmur's loudness."""
        from . import quality as qa
        infos, vectors, clarity, cycles = [], [], {}, {}
        for key, x in signals.items():
            if isinstance(self.seg, SegNetEnsemble):
                post, murmur = self.seg(x)
            else:
                post, murmur = self.seg.predict_proba(sg.with_context(sg.envelopes(x))), None
            states = sg.decode(post, min_cycle=sg.MIN_CYCLE if child else sg.ADULT_MIN_CYCLE)
            infos.append(sg.summary(states))
            c = qa.measure(x, post, states)["consistency"] if isinstance(self.seg, SegNetEnsemble) else float("nan")
            clarity[key] = round(float(c), 3) if np.isfinite(c) else None
            # the picture of one beat, only where the beats are alike enough to trust it; the murmur's part learnt from children
            cycles[key] = mm.heart_cycle(x, states, murmur if child else None) if qa.judge(clarity[key]) == "good" else None
            d = mm.describe_recording(x, states, murmur)
            vectors.append(d.vector() if d is not None else None)
        whole = [i for i in infos if i.get("bpm")]
        out = {"beats": int(sum(i["beats"] for i in infos)),
               "pulse_bpm": round(float(np.median([i["bpm"] for i in whole])), 1) if whole else None,
               "rr_cv": round(float(np.median([i["rr_cv"] for i in whole])), 3) if whole else None,
               "murmur_loud_probability": None,
               # how alike the beats are (cardio.quality): a recording below quality.POOR_BELOW is poor; the person's by the median
               "clarity": clarity,
               "cycles": cycles,
               "recording_quality": qa.judge(float(np.median([v if v is not None else -1.0 for v in clarity.values()])))
               if clarity and isinstance(self.seg, SegNetEnsemble) else None}
        v = fuse(vectors) if child else None
        if v is not None and self.loudness is not None:
            classes = list(self.loudness.classes_)
            out["murmur_loud_probability"] = round(float(self.loudness.predict_proba(v[None])[0][classes.index("loud")]), 3)
        return out


def export(folder: Path, segmentation: Path, patients: Path, report: Path, segnet: Path | None = None) -> dict:
    """The frame model as it is, and the loudness map fit on every development child with a murmur (features from the frame model's
    own out-of-fold cycles, as the server will compute them)."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from .murmur_eval import FEATURES
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(segmentation, folder / "segmentation.pkl")
    if segnet is not None:
        for w in sorted(segnet.glob("fold*/model.pt")):
            (folder / "segnet" / w.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(w, folder / "segnet" / w.parent.name / "model.pt")
    t = pd.read_csv(patients).dropna(subset=["loud", *FEATURES])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))
    model.fit(t[FEATURES].to_numpy(), t["loud"].to_numpy())
    with open(folder / "loudness.pkl", "wb") as f:
        pickle.dump(model, f)
    r = json.loads(report.read_text())
    seg_name = ("SegNet, 5 fold networks: CirCor CV S1 F1 0.966, S2 0.975; PhysioNet b/f (never learnt from) 0.890 / 0.850"
                if segnet is not None else "logistic baseline (cardio.segment), CirCor CV S1 F1 0.918, S2 F1 0.907")
    metrics = {"segmentation": seg_name,
               "loudness": {"children": int(len(t)), "ums": r["loud"]["ums"], "ums_ci95": r["loud"]["ums_ci95"],
                            "states": r.get("states")}}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--segmentation", type=Path, default=Path("runs/segmentation/baseline_model.pkl"))
    ap.add_argument("--patients", type=Path, default=Path("runs/murmur/patients_lr.csv"))
    ap.add_argument("--report", type=Path, default=Path("runs/murmur/report_lr.json"))
    ap.add_argument("--segnet", type=Path, help="SegNet's run (fold*/model.pt): the server then segments with it")
    a = ap.parse_args()
    print(json.dumps(export(a.export, a.segmentation, a.patients, a.report, a.segnet), indent=1))


if __name__ == "__main__":
    main()
