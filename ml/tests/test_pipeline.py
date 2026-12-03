import json
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from cardio import augment, config, dsp, evaluate, manifest, metrics, train
from cardio.model import CardioNet, Ensemble


def fake_circor(root, n=60):
    """Murmur = noise between beats, so a working pipeline has something real to learn."""
    base = root / "circor" / "x"
    (base / "training_data").mkdir(parents=True)
    rng = np.random.default_rng(0)
    links = {0: 1, 1: 0, 8: 9, 9: 8}
    rows = []
    for i in range(n):
        label = ["Absent", "Absent", "Present", "Unknown"][i % 4]
        pid = str(1000 + i)
        rows.append({"Patient ID": pid, "Murmur": label, "Murmur locations": "AV" if label == "Present" else "nan",
                     "Outcome": "Abnormal" if label == "Present" else "Normal", "Campaign": "CC2014",
                     "Additional ID": str(1000 + links[i]) if i in links else "nan"})
        for loc in ("AV", "MV"):
            t = np.arange(4000 * 6) / 4000
            x = np.sin(2 * np.pi * 50 * t) * (np.mod(t, 0.8) < 0.1)
            if label == "Present" and loc == "AV":
                x += 0.5 * rng.standard_normal(len(t)) * ((np.mod(t, 0.8) > 0.1) & (np.mod(t, 0.8) < 0.35))
            if label == "Unknown":
                x = rng.standard_normal(len(t)) * 0.5
            sf.write(base / "training_data" / f"{pid}_{loc}.wav", np.clip(x + 0.01 * rng.standard_normal(len(t)), -2, 2) * 0.3, 4000)
    pd.DataFrame(rows).to_csv(base / "training_data.csv", index=False)


def test_linked_ids_are_one_person():
    g = manifest.person_groups(["1", "2", "3", "4"], ["2", "1", "", "1"])
    assert g["1"] == g["2"] == g["4"] != g["3"]


def test_manifest_has_no_leakage_and_location_labels(tmp_path):
    fake_circor(tmp_path)
    df = manifest.build(tmp_path)
    assert (df.groupby("group").fold.nunique() == 1).all()
    assert df.loc[df.patient == "circor/1000", "group"].iloc[0] == df.loc[df.patient == "circor/1001", "group"].iloc[0]
    assert set(df.fold) == {"test", "0", "1", "2", "3", "4"}
    present = df[df.patient_murmur == config.PRESENT].set_index("location").murmur
    assert (present["AV"] == config.PRESENT).all() and (present["MV"] == config.ABSENT).all()


def test_check_rejects_leak():
    df = pd.DataFrame({"rec_id": ["a", "b"], "group": ["p", "p"], "fold": ["0", "test"]})
    with pytest.raises(ValueError):
        manifest.check(df)


@pytest.mark.parametrize("n", [100, config.WINDOW, config.WINDOW + 1, 3 * config.WINDOW + 7])
def test_windows_cover_signal(n):
    x = np.arange(n, dtype=np.float32)
    w = dsp.windows(x)
    assert w.shape[1] == config.WINDOW and w.max() == n - 1


def test_band_pass_keeps_heart_sounds_removes_drift():
    t = np.arange(40000) / 4000

    def level(f):
        return dsp.condition(np.sin(2 * np.pi * f * t), 4000)[4000:].std()

    assert level(150) > 10 * level(2) and dsp.condition(t, 44100).dtype == np.float32


def test_augment_shape_and_determinism():
    x = np.random.default_rng(0).standard_normal(7000).astype(np.float32)
    a, b = (augment.augment(x, np.random.default_rng(5)) for _ in range(2))
    assert a.shape == (config.WINDOW,) and np.array_equal(a, b) and np.isfinite(a).all()


def test_model_is_gain_invariant_and_small():
    m = CardioNet().eval()
    x = torch.randn(2, config.WINDOW)
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m(x * 0.05)[0], atol=1e-2)
    assert sum(p.numel() for p in m.parameters()) < 1_000_000


def test_frontend_matches_fft():
    f = CardioNet().frontend
    x = torch.randn(1, config.WINDOW)
    x = (x - x.mean()) / x.std(unbiased=False)
    w = np.hanning(129)[:-1]
    ref = np.abs(np.fft.rfft(x[0, :128].numpy() * w, 512)) ** 2
    got = torch.exp(f(x))[0, :, 0].numpy() - 1e-4
    assert np.allclose(got, f.fb[0].numpy() @ ref, rtol=1e-2, atol=1e-2)


def test_every_mel_band_is_used():
    assert (CardioNet().frontend.fb[0].sum(1) > 0.99).all()


def test_weighted_accuracy_matches_challenge_formula():
    y, p = np.array([1, 1, 2, 0, 0]), np.array([1, 0, 2, 0, 1])
    assert metrics.weighted_accuracy(y, p) == pytest.approx((5 + 3 + 1) / (10 + 3 + 2))


def test_end_to_end(tmp_path, monkeypatch):
    root, run = tmp_path / "data", tmp_path / "run"
    root.mkdir()
    fake_circor(root)

    def call(mod, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, argv)])
        mod.main()

    call(manifest, "--root", root)
    call(train, "--root", root, "--out", run, "--epochs", 12, "--batch", 16, "--width", 8, "--workers", 0, "--lr", 0.01)
    call(evaluate, "--root", root, "--run", run, "--final")
    res = json.loads((run / "metrics.json").read_text())
    assert res["oof"]["auroc_present"]["value"] > 0.8
    assert "test" in res


def test_phone_and_evaluation_aggregate_identically():
    """Thresholds tuned in evaluate.py are only valid if the phone (mean of Ensemble outputs over windows) gives the same numbers."""
    models = [CardioNet(8).eval(), CardioNet(8).eval()]
    sig = {"r": np.random.default_rng(0).standard_normal(3 * config.WINDOW + 11).astype(np.float32)}
    df = pd.DataFrame([dict(rec_id="r", patient="p", group="p", dataset="d", source="s", location="", murmur=0, patient_murmur=0, abnormal=0)])
    py = evaluate.ensemble_probs(models, df, sig, torch.device("cpu"), 1.7).iloc[0]
    with torch.no_grad():
        murmur, abnormal, _ = Ensemble(models, 1.7)(torch.from_numpy(dsp.windows(sig["r"])))
    assert murmur.mean(0).numpy()[1:] == pytest.approx([py.p_present, py.p_unknown], abs=1e-5)
    assert float(abnormal.mean()) == pytest.approx(py.p_abnormal, abs=1e-5)


def test_coreml_conversion(tmp_path):
    pytest.importorskip("coremltools")
    from cardio.export import export_coreml
    diff = export_coreml([CardioNet(8).eval(), CardioNet(8).eval()], 1.3, tmp_path)
    assert (tmp_path / "CardioModel.mlpackage").exists() and (diff is None or diff < 1e-3)


def test_onnx_parity(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from cardio.export import export
    assert export([CardioNet(8).eval(), CardioNet(8).eval()], 1.3, tmp_path) < 1e-4
    parity = json.loads((tmp_path / "parity.json").read_text())
    assert sum(parity["model"]["murmur"]) == pytest.approx(1, abs=1e-5)
