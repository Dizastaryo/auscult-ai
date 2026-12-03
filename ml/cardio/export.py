"""Export the ensemble to ONNX with metadata and parity vectors for the app tests."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from . import __version__, config, dsp
from .evaluate import load_models
from .model import Ensemble


def export(models, temperature: float, out: Path) -> float:
    """Returns the largest absolute PyTorch/ONNX difference; raises when it is not negligible."""
    import onnxruntime as ort
    out.mkdir(parents=True, exist_ok=True)
    net = Ensemble([m.cpu() for m in models], temperature).eval()
    x = torch.randn(2, config.WINDOW, generator=torch.Generator().manual_seed(0))
    names = ["murmur", "abnormal", "attention"]
    torch.onnx.export(net, (x,), str(out / "cardio.onnx"), input_names=["wave"], output_names=names, opset_version=17,
                      dynamic_axes={k: {0: "batch"} for k in ["wave", *names]}, dynamo=False)
    with torch.no_grad():
        ref = [o.numpy() for o in net(x)]
    got = ort.InferenceSession(str(out / "cardio.onnx"), providers=["CPUExecutionProvider"]).run(None, {"wave": x.numpy()})
    diff = max(float(np.abs(r - g).max()) for r, g in zip(ref, got))
    if diff > 1e-4:
        raise RuntimeError(f"ONNX parity failed: {diff}")
    raw = np.random.default_rng(1).standard_normal(3 * 4000) * 0.1  # 4 kHz input exercises the resampler as well
    (out / "parity.json").write_text(json.dumps({
        "condition": {"sample_rate": 4000, "input": raw.tolist(), "output": dsp.condition(raw, 4000).tolist()},
        "model": {"wave": x[0].tolist(), "murmur": ref[0][0].tolist(), "abnormal": float(ref[1][0])}}))
    return diff


def export_coreml(models, temperature: float, out: Path) -> float | None:
    """Core ML package for iOS. Returns the PyTorch/Core ML difference on macOS; None elsewhere, where Core ML cannot run."""
    import coremltools as ct
    net = Ensemble([m.cpu() for m in models], temperature).eval()
    x = torch.randn(1, config.WINDOW, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        traced = torch.jit.trace(net, x)
        ref = [o.numpy() for o in net(x)]
    names = ["murmur", "abnormal", "attention"]
    # FLOAT32 is required: spectral power overflows half precision.
    model = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT32,
                       inputs=[ct.TensorType(name="wave", shape=(1, config.WINDOW))], outputs=[ct.TensorType(name=n) for n in names])
    model.short_description = "Heart murmur screening. Research use only, not a medical device."
    model.version = __version__
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "CardioModel.mlpackage"))
    if sys.platform != "darwin":
        return None
    got = model.predict({"wave": x.numpy()})
    diff = max(float(np.abs(r - got[n]).max()) for r, n in zip(ref, names))
    if diff > 1e-3:
        raise RuntimeError(f"Core ML parity failed: {diff}")
    return diff


def finite(v):
    """NaN is not valid JSON and would make the app reject the whole file."""
    if isinstance(v, dict):
        return {k: finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [finite(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/base"))
    p.add_argument("--out", type=Path, default=Path("runs/base/export"))
    p.add_argument("--coreml", action="store_true", help="also write CardioModel.mlpackage (Linux/macOS)")
    a = p.parse_args()
    res = json.loads((a.run / "metrics.json").read_text())
    diff = export(load_models(a.run, "cpu"), res["temperature"], a.out)
    meta = {"version": __version__, "sample_rate": config.SAMPLE_RATE, "window": config.WINDOW, "hop": config.HOP, "band_hz": config.BAND_HZ,
            "sos": dsp.SOS.tolist(), "classes": config.MURMUR_CLASSES, "thresholds": res["thresholds"], "metrics": res, "onnx_max_diff": diff}
    (a.out / "metadata.json").write_text(json.dumps(finite(meta), indent=1, allow_nan=False))
    print(f"exported, max PyTorch/ONNX difference {diff:.2e}")
    if a.coreml:
        print("Core ML difference:", export_coreml(load_models(a.run, "cpu"), res["temperature"], a.out))


if __name__ == "__main__":
    main()
