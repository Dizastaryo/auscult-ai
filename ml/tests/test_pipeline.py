import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from cardio import augment, compare, config, distill, dsp, evaluate, manifest, metrics, train, types
from cardio.model import M2D, Frontend, HeartNet, NativeFrontend, freq_mixstyle, pool, slaney_filters


@pytest.fixture(scope="module", autouse=True)
def synthetic_split():
    """These tests make up their own children: their folds are computed, the frozen split is for the real data only."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(manifest, "FROZEN", Path("no-frozen-split-for-synthetic-data.csv"))
        yield


def tone(rng, ill: bool, rate: int, seconds: float = 6):
    """Murmur = noise between beats, so a working pipeline has something real to learn."""
    t = np.arange(int(rate * seconds)) / rate
    x = np.sin(2 * np.pi * 50 * t) * (np.mod(t, 0.8) < 0.1)
    if ill:
        x += 0.5 * rng.standard_normal(len(t)) * ((np.mod(t, 0.8) > 0.1) & (np.mod(t, 0.8) < 0.35))
    return np.clip(x + 0.01 * rng.standard_normal(len(t)), -2, 2) * 0.3


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Small datasets with the folder layouts and traps of the real ones."""
    r, rng = tmp_path_factory.mktemp("data"), np.random.default_rng(0)
    base = r / "circor"
    (base / "training_data").mkdir(parents=True)
    links, rows = {0: 1, 1: 0, 8: 9, 9: 8}, []
    for i in range(60):
        label = ["Absent", "Absent", "Present", "Unknown"][i % 4]
        pid = str(1000 + i)
        rows.append({"Patient ID": pid, "Murmur": label, "Murmur locations": "AV" if label == "Present" else "nan", "Campaign": f"CC201{4 + i % 2}",
                     "Outcome": "Abnormal" if (label == "Present" and i % 20 != 2) or i % 12 == 0 else "Normal",
                     "Additional ID": str(1000 + links[i]) if i in links else "nan",
                     "Pregnancy status": str(i == 5), "Age": "Neonate" if i == 4 else "Child"})
        for loc in ("AV", "MV"):
            x = rng.standard_normal(24000) * 0.15 if label == "Unknown" else tone(rng, label == "Present" and loc == "AV", 4000)
            sf.write(base / "training_data" / f"{pid}_{loc}.wav", x, 4000)
    pd.DataFrame(rows).to_csv(base / "training_data.csv", index=False)

    z, clean = r / "ZCHSound", []
    (z / "clean").mkdir(parents=True)
    (z / "__MACOSX").mkdir()
    for i in range(64):
        ill = i % 2
        clean.append({"fileName": f"ZCH{i:04d}.wav", "gender": "M", "age(days)": [100, 600, 2000][i % 3], "diagnosis": ["VSD", "ASD", "PDA", "PFO"][i // 2 % 4] if ill else "NORMAL", "传感器": ""})
        sf.write(z / "clean" / f"ZCH{i:04d}.wav", tone(rng, bool(ill), 4000), 4000)
    (z / "clean" / "ZCH0002.wav").write_bytes((z / "clean" / "ZCH0000.wav").read_bytes())    # a copy under another child's name
    clean[5]["age(days)"] = 80     # too young
    sf.write(z / "clean" / "ZCH0942.wav", tone(rng, False, 4000), 4000)     # newborn: listed only in the second table, must stay out
    pd.DataFrame(clean).to_csv(z / "Clean Heartsound Data Details.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"fileName": "ZCH0942.wav", "gender": "F", "age(days)": 1, "diagnosis": "NORMAL"}]).to_csv(
        z / "Noise Heartsound Data Details.csv", index=False, sep=";")

    b = r / "bmdhs" / "repo"
    (b / "train").mkdir(parents=True)
    rows = []
    for i in range(30):
        ill = i % 3 != 0
        row = {"patient_id": f"p{i}", "AS": int(ill and i % 2), "AR": 0, "MR": int(ill and not i % 2), "MS": 0, "N": int(not ill)}
        if i == 29:
            row |= {k: "N/A" for k in ("AS", "AR", "MR", "MS", "N")}
        for k in range(1, 9):
            row[f"recording_{k}"] = f"X_{i}_sup_{k}" if k <= 2 else ""
            if k <= 2:
                sf.write(b / "train" / f"X_{i}_sup_{k}.wav", tone(rng, ill, 4000), 4000)
        rows.append(row)
    pd.DataFrame(rows).to_csv(b / "train.csv", index=False)
    pd.DataFrame({"patient_id": ["p0"]}).to_csv(b / "additional_metadata.csv", index=False)

    return r


@pytest.fixture(scope="module")
def df(root):
    return manifest.build(root)


# ---- data rules found in the analysis

def test_linked_ids_are_one_person(df):
    g = manifest.person_groups(["1", "2", "3", "4"], ["2", "1", "", "1"])
    assert g["1"] == g["2"] == g["4"] != g["3"]
    assert df[df.patient.isin(["circor/1000", "circor/1001"])].group.nunique() == 1


def test_no_person_in_two_folds(df):
    assert (df.groupby("group").fold.nunique() == 1).all()
    for k in range(config.CV_FOLDS):
        tr, va = df[~df.fold.isin([str(k), "test"])], df[df.fold == str(k)]
        assert not set(tr.group) & set(va.group)
    assert set(df[df.fold == "test"].dataset) == {"circor", "zchsound"}


def test_check_rejects_leak_and_stray_labels(df):
    bad = df.copy()
    i = bad[bad.patient == "circor/1006"].index[0]
    bad.loc[i, "fold"] = "0" if bad.loc[i, "fold"] != "0" else "1"
    with pytest.raises(ValueError, match="more than one fold"):
        manifest.check(bad)
    with pytest.raises(ValueError, match="without a diagnosis"):
        manifest.check(df.assign(pathology=config.IGNORE))


def test_murmur_is_labelled_where_it_was_heard(df):
    c = df[(df.dataset == "circor") & (df.patient_murmur == config.PRESENT)].groupby("location").murmur.unique()
    assert list(c["AV"]) == [config.PRESENT] and list(c["MV"]) == [config.ABSENT]


def test_who_teaches_the_diagnosis(df):
    c = df[df.dataset == "circor"]
    silent = c[(c.pathology == 1) & (c.patient_murmur != config.PRESENT)]
    innocent = c[(c.pathology == 0) & (c.patient_murmur == config.PRESENT)]
    assert len(silent) and (silent.weight == 0).all()
    assert len(innocent) and (innocent.weight == config.INNOCENT_WEIGHT).all()
    assert (c.drop(silent.index).drop(innocent.index).weight == 1).all()
    assert not {"circor/1004", "circor/1005"} & set(c.patient)      # newborn, pregnant woman


def test_zchsound_rules(df):
    z = df[df.rec_id.str.startswith("zch/")].set_index("rec_id")
    assert "zch/ZCH0002" not in z.index                                             # copy removed
    assert "PFO" not in set(z.diagnosis) and "zch/ZCH0942" not in z.index and "zch/ZCH0005" not in z.index
    assert (z[z.pathology == 1].type.map(lambda k: config.TYPES[k]) == z[z.pathology == 1].diagnosis).all()
    assert (z[z.pathology == 0].type == config.IGNORE).all() and (df[df.dataset == "circor"].type == config.IGNORE).all()
    assert set(z.stratum) == {"zch_0-1y", "zch_1-3y", "zch_3y+"}


def test_only_the_chosen_datasets(df):
    assert set(df.dataset) == {"circor", "zchsound"} == set(config.SHARE)
    assert sum(config.SHARE.values()) == pytest.approx(1)
    assert set(df.fold) == {"test", *"01234"}


def test_sampling_hides_device_and_age(df):
    b = train.bags(df[df.fold != "test"])
    b["w"] = train.sampling_weights(b)
    assert b.w.sum() == pytest.approx(1)
    for name, share in b.groupby("dataset").w.sum().items():
        assert share == pytest.approx(config.SHARE[name])
    for _, d in b[b.weight > 0].groupby(["dataset", "stratum"]):
        if d.pathology.nunique() == 2:
            assert d[d.pathology == 1].w.sum() == pytest.approx(d[d.pathology == 0].w.sum())
    silent = b[b.weight == 0]
    assert 0 < silent.w.sum() < 0.2


def test_every_defect_has_the_same_influence():
    """40 VSD, 10 ASD, 4 PDA: sampling times loss weight is equal, and the share of ill children stays what it was."""
    kinds = [0] * 40 + [1] * 10 + [2] * 4
    b = pd.DataFrame({"patient": [f"z{i}" for i in range(74)], "dataset": "zchsound", "stratum": "zch_3y+", "pathology": [1] * 54 + [0] * 20,
                      "weight": 1.0, "type": kinds + [config.IGNORE] * 20})
    w = train.sampling_weights(b)
    influence = [w[b.type == i].sum() * float(train.type_weights(b)[i]) for i in range(3)]
    assert influence == pytest.approx([influence[0]] * 3, rel=1e-5)
    assert w[b.pathology == 1].sum() == pytest.approx(w[b.pathology == 0].sum())
    one = w[(b.type == 2).to_numpy()][0] / w[(b.type == 0).to_numpy()][0]
    assert one == pytest.approx(np.sqrt(10), rel=1e-5)             # a PDA child is seen 3 times as often, not 10


def test_probe_is_fitted_without_the_judged_fold():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], [60, 40, 15])
    fold = np.tile(np.arange(5), 23).astype(str)
    x = rng.standard_normal((115, 50))
    x[:, :3] += 3 * np.eye(3)[y]
    p = types.probe_oof(x, y, fold)
    assert np.allclose(p.sum(1), 1) and (p.argmax(1) == y).mean() > 0.8
    corrupted = y.copy()
    corrupted[fold == "0"] = (y[fold == "0"] + 1) % 3                # labels of fold 0 must not matter for its own predictions
    assert np.allclose(types.probe_oof(x, corrupted, fold)[fold == "0"], p[fold == "0"])


def test_probe_survives_a_defect_missing_from_the_other_folds():
    rng = np.random.default_rng(1)
    y = np.array([0, 1] * 12 + [2] * 4)
    fold = np.array(["0", "0", "1", "1"] * 6 + ["1"] * 4)          # PDA only in fold 1
    p = types.probe_oof(rng.standard_normal((28, 10)), y, fold)
    assert np.allclose(p.sum(1), 1) and (p[fold == "1", 2] == 0).all()


# ---- signal and network

@pytest.mark.parametrize("n", [100, config.WINDOW, config.WINDOW + 1, 3 * config.WINDOW + 7])
def test_windows_cover_signal(n):
    w = dsp.windows(np.arange(n, dtype=np.float32))
    assert w.shape[1] == config.WINDOW and w.max() == n - 1


def test_augment_shape_and_determinism():
    x = np.random.default_rng(0).standard_normal(7000).astype(np.float32)
    for s in range(30):
        a, b = (augment.augment(x, np.random.default_rng(s)) for _ in range(2))
        assert a.shape == (config.WINDOW,) and np.array_equal(a, b) and np.isfinite(a).all()


def test_frontend_cancels_gain_and_sensor_response():
    f = Frontend()
    t = np.arange(config.WINDOW) / config.SAMPLE_RATE
    rng = np.random.default_rng(0)
    x = torch.tensor(np.sin(2 * np.pi * 60 * t) * (np.mod(t, 0.8) < 0.1) + 0.2 * rng.standard_normal(len(t)), dtype=torch.float32)[None]
    a, b = f(x), f(x * 0.02)
    assert a.shape[1:3] == (3, 64) and torch.allclose(a, b, atol=1e-2)
    spec = torch.fft.rfft(x)                                     # a sensor that tilts the spectrum by 12 dB
    y = torch.fft.irfft(spec * torch.linspace(1, 4, spec.shape[1]), x.shape[1])
    change = [(f(x)[:, c] - f(y)[:, c]).abs().mean().item() for c in range(3)]
    assert change[2] < 0.25 * change[0]                          # the third view barely notices


def test_every_mel_band_is_used():
    assert (Frontend().fb[0].sum(1) > 0.99).all()


def test_mixstyle_keeps_shape_and_changes_statistics():
    x = torch.randn(8, 3, 64, 50) + torch.arange(8.)[:, None, None, None]
    y = freq_mixstyle(x, p=1.0)
    assert y.shape == x.shape and torch.isfinite(y).all() and not torch.allclose(x, y)


def test_pool_is_between_mean_and_max_and_matches_numpy(df):
    z = torch.tensor([[0.1, 2.0, -1.0, 0.4]])
    r = torch.tensor(1.8)
    p = float(pool(z, r))
    assert float(z.mean()) < p < float(z.max())
    rec = df[df.patient == "circor/1006"].assign(logit=[0.1, 2.0], sharpness=1.8, **{c: 0.0 for c in metrics.PROBS})
    assert metrics.patient_table(rec).logit.iloc[0] == pytest.approx(float(pool(torch.tensor([[0.1, 2.0]]), r)), abs=1e-5)


def test_loss_ignores_missing_labels():
    z, m, k = (torch.randn(*s, requires_grad=True) for s in ((4,), (4, 4, 3), (4, 3)))
    no_murmur, no_type = torch.full((4, 4), config.IGNORE), torch.full((4,), config.IGNORE)
    loss = train.loss_fn((z, m, k), no_murmur, torch.tensor([1, 0, 1, 0]), torch.tensor([1.0, 1, 1, 0]), no_type)
    loss.backward()
    assert torch.isfinite(loss) and z.grad[3] == 0 and (z.grad[:3] != 0).all() and m.grad.abs().sum() == 0 and k.grad.abs().sum() == 0
    nothing = train.loss_fn((z, m, k), no_murmur, torch.zeros(4, dtype=torch.long), torch.zeros(4), no_type)
    assert float(nothing) == 0
    typed = train.loss_fn((z, m, k), no_murmur, torch.ones(4, dtype=torch.long), torch.zeros(4), torch.tensor([2, -1, -1, -1]))
    k.grad = None
    typed.backward()
    assert (k.grad[0] != 0).any() and k.grad[1:].abs().sum() == 0


def test_native_frontend_equals_the_16_khz_spectrogram_of_m2d():
    """Independent computation: upsample to 16 kHz and follow the M2D recipe literally."""
    from scipy.signal import resample_poly
    rng = np.random.default_rng(0)
    x = np.convolve(rng.standard_normal(config.WINDOW), np.ones(4) / 4, "same")
    up = resample_poly(x, 8, 1)
    up = 0.05 * (up - up.mean()) / up.std()
    pad, w = np.pad(up, 200, mode="constant"), np.hanning(401)[:-1]
    frames = np.stack([pad[i * 160:i * 160 + 400] * w for i in range(500)])
    ref = (np.log(np.abs(np.fft.rfft(frames, axis=1)) ** 2 @ slaney_filters().T + 1.19e-7) + 7.1) / 4.2
    got = NativeFrontend()(torch.tensor(x, dtype=torch.float32)[None])[0, 0].numpy().T
    inner = (slice(5, 495), slice(2, 22))                        # below 900 Hz, away from the edges
    assert got.shape == (500, 80)
    assert np.abs(got[inner] - ref[inner]).mean() < 0.05
    assert np.allclose(got[:, 40:], got[0, 79])                  # nothing above 1 kHz


def test_m2d_checkpoint_loading(tmp_path):
    sd = {k: torch.randn_like(v) for k, v in M2D(1, 1, None).vit.state_dict().items()}
    sd["pos_embed"] = torch.randn(1, 191, 768)
    torch.save(sd, tmp_path / "c.pth")
    one = M2D(1, 1, tmp_path / "c.pth").vit.state_dict()
    assert torch.equal(one["blocks.0.attn.qkv.weight"], sd["blocks.0.attn.qkv.weight"])
    grid = sd["pos_embed"][0, 1:].reshape(5, 38, 768)
    assert torch.equal(one["pos_embed"][0, 1:].reshape(5, 31, 768), grid[:, :31]) and torch.equal(one["pos_embed"][0, 0], sd["pos_embed"][0, 0])
    three = M2D(3, 1, tmp_path / "c.pth").vit.state_dict()["patch_embed.proj.weight"]
    assert torch.allclose(three.sum(1, keepdim=True), sd["patch_embed.proj.weight"], atol=1e-5)
    del sd["norm.weight"]
    torch.save(sd, tmp_path / "bad.pth")
    with pytest.raises(RuntimeError, match="do not fit"):
        M2D(1, 1, tmp_path / "bad.pth")


def test_m2d_without_weights_is_refused(monkeypatch):
    monkeypatch.delenv("M2D_WEIGHTS", raising=False)
    with pytest.raises(FileNotFoundError):
        HeartNet("m2d", pretrained=True)


@pytest.mark.parametrize("name", ["cnn8", "tf_efficientnetv2_b0.in1k", "m2d@1", "m2d-zoom@1"])
def test_backbones(name):
    m = HeartNet(name).train()
    z, murmur, kind = m.bag(torch.randn(2, config.BAG, config.WINDOW))
    assert z.shape == (2,) and murmur.shape == (2, config.BAG, 3) and kind.shape == (2, 3)
    assert m.type(torch.float32) is m                             # no head hides a method of nn.Module
    z.sum().backward()
    assert m.rho.grad is not None


# ---- evaluation

def scored(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame(dict(dataset=rng.choice(["circor", "zchsound"], n), source="s", stratum="zch_3y+", group=np.arange(n).astype(str), diagnosis="NORMAL",
                             fold=rng.integers(0, 5, n).astype(str), patient_murmur=config.IGNORE, pathology=y, type=config.IGNORE, weight=1.0,
                             logit=3 * y + rng.normal(0, 2, n) + 5, **{c: 0.0 for c in metrics.PROBS}))


def test_calibration_and_zones():
    t = metrics.apply(scored(), metrics.tune(scored()))
    assert t.score[t.pathology == 1].mean() > 0.6 > 0.4 > t.score[t.pathology == 0].mean()
    r = metrics.report(t)
    assert r["sensitivity_when_clear"] >= r["sensitivity"] and r["specificity_when_clear"] >= r["specificity"] and 0 < r["unclear"] < 0.6


def test_inaudible_disease_does_not_move_thresholds():
    t = scored()
    extra = t[t.pathology == 1].head(60).assign(weight=0.0, logit=-20.0)
    assert metrics.tune(pd.concat([t, extra])) == metrics.tune(t)


def test_type_report_and_selection():
    t = scored(60).assign(dataset="zchsound", pathology=1, type=np.arange(60) % 3)
    for j, k in enumerate(config.TYPES):
        t[f"p_{k}"] = np.where(t.type == j, 0.8, 0.1)
    r = metrics.type_report(t)
    assert r["top1"] == 1 and r["chance"] == pytest.approx(1 / 3) and r["auroc_PDA"] == 1
    assert 0.5 < metrics.selection_score(metrics.crossfit(scored())) <= 1


def test_crossfit_never_uses_own_fold():
    t = scored()
    flipped = t.assign(pathology=np.where(t.fold == "0", 1 - t.pathology, t.pathology))
    a, b = metrics.crossfit(t), metrics.crossfit(flipped)
    assert np.allclose(a[a.fold == "0"].score, b[b.fold == "0"].score) and not np.allclose(a[a.fold == "1"].score, b[b.fold == "1"].score)


def test_weighted_accuracy_matches_challenge_formula():
    assert metrics.weighted_accuracy(np.array([1, 1, 2, 0, 0]), np.array([1, 0, 2, 0, 1])) == pytest.approx((5 + 3 + 1) / (10 + 3 + 2))


def test_end_to_end(root, tmp_path, monkeypatch):
    def call(mod, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, argv)])
        mod.main()

    call(manifest, "--root", root, "--cache")
    quick = ("--root", root, "--backbone", "cnn4", "--batch", 8, "--workers", 0, "--lr", 0.01)
    run = tmp_path / "all"
    call(train, "--out", run, "--epochs", 8, "--bags", 72, "--folds", 0, 1, *quick)
    call(evaluate, "--root", root, "--run", run, "--final", "--bootstrap", 20)
    res = json.loads((run / "metrics.json").read_text())
    assert set(res["oof"]["datasets"]) == {"circor", "zchsound"}
    assert "top1" in res["oof"]["datasets"]["zchsound"]["defect_type"] and 0 < res["selection"] <= 1
    assert set(res["test"]["datasets"]) == {"circor", "zchsound"}
    assert res["oof"]["datasets"]["zchsound"]["auroc"]["value"] > 0.8
    hidden = tmp_path / "no_zchsound"
    call(train, "--out", hidden, "--exclude", "zchsound", "--folds", 0, "--epochs", 1, "--bags", 8, *quick)
    call(evaluate, "--root", root, "--run", hidden, "--transfer", "--bootstrap", 5)
    assert set(json.loads((hidden / "metrics.json").read_text())["transfer"]["datasets"]) == {"zchsound"}
    call(compare, run, hidden)
    call(compare, "--best", run, hidden)
    call(types, "--root", root, "--run", run, "--backbone", "m2d@1", "--no-pretrained", "--bootstrap", 20)
    t = json.loads((run / "types.json").read_text())
    assert set(t["options"]) == {"network", "probe", "blend"} and sorted(t["named_defects"] + t["other_defects"]) == sorted(config.TYPES)
    assert len(compare.blends([run, run])) == 3


def test_resume_gives_a_finished_fold(root, tmp_path, monkeypatch):
    args = ["x", "--root", str(root), "--out", str(tmp_path / "r"), "--backbone", "cnn4", "--batch", "8", "--workers", "0", "--folds", "0", "--bags", "16", "--epochs", "2"]
    monkeypatch.setattr(sys, "argv", args)
    real, calls = torch.save, []

    def crash_after_first_epoch(obj, f):
        real(obj, f)
        calls.append(f)
        if len(calls) == 1:
            raise KeyboardInterrupt

    manifest.build(root).to_csv(root / "manifest.csv", index=False)
    monkeypatch.setattr(train.torch, "save", crash_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        train.main()
    (tmp_path / "r" / "fold0" / "last.tmp").replace(tmp_path / "r" / "fold0" / "last.pt")
    train.main()
    assert (tmp_path / "r" / "fold0" / "done.json").exists() and not (tmp_path / "r" / "fold0" / "last.pt").exists()


def test_saved_half_precision_model_gives_the_same_answer(root, tmp_path, monkeypatch):
    """What the server will load: model.pt is stored in fp16."""
    m = HeartNet("cnn8").eval()
    (tmp_path / "fold0").mkdir()
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, tmp_path / "fold0" / "model.pt")
    (tmp_path / "fold0" / "done.json").write_text(json.dumps({"epochs": 1, "backbone": "cnn8"}))
    back = evaluate.load_models(tmp_path, "cpu")[0]
    x = torch.randn(2, config.WINDOW)
    with torch.no_grad():
        assert torch.allclose(m(x)[0], back(x)[0], atol=2e-2)
    assert next(back.parameters()).dtype == torch.float32


def test_m2d_trains_predicts_and_is_saved(root, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--out", str(tmp_path / "m"), "--backbone", "m2d@1", "--no-pretrained", "--batch", "4",
                                      "--workers", "0", "--folds", "0", "--bags", "8", "--epochs", "1"])
    manifest.build(root).to_csv(root / "manifest.csv", index=False)
    train.main()
    oof = pd.read_csv(tmp_path / "m" / "fold0" / "oof.csv")
    assert np.isfinite(oof.logit).all() and set(oof.dataset) == {"circor", "zchsound"}
    assert evaluate.load_models(tmp_path / "m", "cpu")[0].name == "m2d@1"


def test_student_learns_and_teacher_stays_frozen():
    torch.manual_seed(0)
    student, teacher = HeartNet("cnn4").train(), HeartNet("cnn4").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    x = torch.randn(3, config.BAG, config.WINDOW)
    y = (torch.zeros(3, config.BAG, dtype=torch.long), torch.tensor([0, 1, 1]), torch.ones(3), torch.tensor([-1, 0, 2]))
    distill.distill_loss(train.outputs(student, teacher, x), *y).backward()
    assert all(p.grad is not None for p in student.parameters() if p.requires_grad)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(before[k], v) for k, v in teacher.state_dict().items())


def test_distill_loss_parts():
    torch.manual_seed(1)
    out = (torch.randn(4), torch.randn(4, config.BAG, 3), torch.randn(4, 3))
    y = (torch.zeros(4, config.BAG, dtype=torch.long), torch.tensor([0, 1, 0, 1]), torch.ones(4), torch.tensor([-1, 0, -1, 1]))
    assert torch.allclose(distill.distill_loss((out, out), *y, alpha=0.0), train.loss_fn(out, *y))
    same = distill.soft_ce(out[1], out[1], 2.0)
    assert abs(float(same)) < 1e-6 and float(distill.soft_ce(out[1], -out[1], 2.0)) > 0.01
    # the soft binary part is smallest where the student agrees with the teacher
    t = torch.tensor([2.0])
    assert distill.soft_bce(t, t, 2.0) < distill.soft_bce(torch.tensor([-2.0]), t, 2.0)


def test_student_end_to_end(root, tmp_path, monkeypatch):
    def call(mod, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, argv)])
        mod.main()

    call(manifest, "--root", root, "--cache")
    quick = ("--root", root, "--batch", 8, "--workers", 0, "--lr", 0.01, "--bags", 72, "--epochs", 8, "--folds", 0, 1)
    teacher, student = tmp_path / "teacher", tmp_path / "student"
    call(train, "--out", teacher, "--backbone", "cnn8", *quick)
    call(distill, "--teacher", teacher, "--out", student, "--backbone", "cnn4", *quick)
    assert json.loads((student / "fold0" / "done.json").read_text())["teacher"] == str(teacher)
    call(evaluate, "--root", root, "--run", student, "--final", "--bootstrap", 20)
    res = json.loads((student / "metrics.json").read_text())
    assert res["oof"]["datasets"]["zchsound"]["auroc"]["value"] > 0.8 and set(res["test"]["datasets"]) == {"circor", "zchsound"}
    with pytest.raises(SystemExit, match="no weights for folds"):
        call(distill, "--teacher", tmp_path / "nothing", "--out", tmp_path / "s2", "--backbone", "cnn4", *quick)


def test_fft_spectrum_equals_the_convolution():
    """The server and the CPU training (cardio.distill_cached) compute the spectrograms through an FFT, the GPU training through the
    convolution. They must agree, and without the switch training uses the convolution."""
    torch.manual_seed(3)
    f = Frontend(64).eval()
    x = torch.randn(4, config.WINDOW)
    with torch.no_grad():
        slow = f(x)
        f.fast = True
        fast = f(x)
    assert torch.allclose(slow, fast, atol=1e-4)
    f.train()
    assert torch.allclose(f(x), slow, atol=1e-4)
    f.fast = False
    assert torch.equal(f(x), slow)
