import json
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from cardio import adult, adult_eval, adult_train, config, distill, rhythm, train
from cardio.model import EF_STEPS, AdultNet, HeartNet


def beats(rng, seconds, irregular, hr=70):
    t, out = 0.3, []
    while t < seconds - 0.3:
        out.append(t)
        t += 60 / hr * (rng.uniform(0.6, 1.4) if irregular else rng.uniform(0.98, 1.02))
    return np.array(out)


def sound(times, seconds, rng, weak=False, sr=4000):
    """A weak heart: quieter and duller first sound."""
    x, n = 0.002 * rng.standard_normal(int(seconds * sr)), int(0.1 * sr)
    k = np.arange(n) / sr
    for t in times:
        i = int(t * sr)
        s1 = np.exp(-k / 0.02) * np.sin(2 * np.pi * (35 if weak else 90) * k)
        x[i:i + n] += s1[:len(x[i:i + n])] * (0.05 if weak else 0.1)
        j = i + int(0.3 * sr)
        x[j:j + n] += 0.06 * (np.exp(-k / 0.015) * np.sin(2 * np.pi * 110 * k))[:max(0, len(x) - j)][:n] if j < len(x) else 0
    return np.clip(x, -1, 1)


def ecg(times, seconds, rng, sr=500):
    t = np.arange(int(seconds * sr)) / sr
    return sum(np.exp(-((t - b) / 0.012) ** 2) for b in times) * 0.3 + 0.01 * rng.standard_normal(len(t)) + 0.1 * np.sin(2 * np.pi * 0.2 * t)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r, rng = tmp_path_factory.mktemp("adult"), np.random.default_rng(0)
    for k in range(6):
        test = k == 5
        base = r / ("HFrEF_community" if test else "HFrEF_5_folds")
        d = base / ("test_set" if test else f"fold_{k}")
        d.mkdir(parents=True)
        lines = []
        for i in range(12):
            pid, weak, irr = f"{'2024' if test else '6001'}{k}{i:03d}", i < 4, i in (3, 10, 11)
            ef = 0.3 + 0.02 * i if weak else 0.55 + 0.01 * i
            if test:
                lines.append(f"{pid},{ef:.2f}")
            for site in adult.SITES:
                b = beats(rng, 16, irr)
                sf.write(d / f"{pid}_{site}_PCG.wav", sound(b, 16, rng, weak), 4000)
                sf.write(d / f"{pid}_{site}_ECG.wav", ecg(b, 16, rng), 500)
                if not test:
                    lines.append(f"{pid}_{site},{ef:.2f}")
        (base / ("test_set_label.csv" if test else f"fold_{k}_label.csv")).write_text("\n".join(lines))
    adult.build(r).to_csv(r / "adult_manifest.csv", index=False)
    return r


@pytest.fixture(scope="module")
def df(root):
    return adult.read(root)


def test_manifest(df):
    assert df.patient.nunique() == 72 and (df.groupby("patient").size() == 4).all()
    assert set(df.fold) == {*"01234", "community"} and (df.groupby("patient").fold.nunique() == 1).all()
    assert (df.low == (df.ef <= 0.40)).all()


def test_ecg_truth_matches_how_the_signal_was_made(df):
    p = df.drop_duplicates("patient")
    made = p.patient.str[-3:].astype(int).isin([3, 10, 11])
    assert (p.irregular[made] == 1).all() and (p.irregular[~made] == 0).all()
    assert p.hr_ecg[~made].between(66, 74).all()


def test_occasional_extra_beats_are_neither_class():
    assert rhythm.irregular_label(np.array([0.1, 0.12, 0.08, 0.1])) == config.IGNORE
    assert rhythm.irregular_label(np.array([0.5, 0.6, 0.02, 0.5])) == config.IGNORE      # regular in one recording: not permanent
    assert rhythm.irregular_label(np.array([0.5, np.nan, np.nan, 0.5])) == config.IGNORE
    assert rhythm.irregular_label(np.array([0.5, 0.4, 0.45, 0.6])) == 1 and rhythm.irregular_label(np.zeros(4)) == 0


def test_manifest_rejects_contradictions(root, tmp_path):
    import shutil
    shutil.copytree(root / "HFrEF_5_folds", tmp_path / "HFrEF_5_folds")
    shutil.copytree(root / "HFrEF_community", tmp_path / "HFrEF_community")
    f = tmp_path / "HFrEF_5_folds" / "fold_1_label.csv"
    f.write_text(f.read_text() + "\n60010000_APEX,0.9")
    with pytest.raises(ValueError, match="two different"):
        adult.labels(tmp_path)


@pytest.mark.parametrize("hr", [50, 70, 100, 130])
def test_pulse_from_sound(hr):
    rng = np.random.default_rng(hr)
    r = rhythm.sound_rhythm(sound(beats(rng, 20, False, hr), 20, rng, sr=2000), 2000)
    assert abs(r["bpm"] - hr) <= 3 and r["strength"] > 0.5


def test_silence_and_noise_give_no_confident_pulse():
    assert rhythm.sound_rhythm(np.zeros(20000))["strength"] == 0
    assert rhythm.sound_rhythm(np.random.default_rng(0).standard_normal(40000))["strength"] < 0.3


def test_rhythm_evaluation_is_cross_fitted(root, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--out", str(tmp_path)])
    rhythm.main()
    r = json.loads((tmp_path / "rhythm.json").read_text())
    assert r["main_hospital"]["auroc_clear_cases"] > 0.9 and r["community"]["people"] == 12
    assert r["main_hospital"]["pulse"]["within_5_bpm"] > 0.9
    m = json.loads((tmp_path / "rhythm_model.json").read_text())
    t = pd.read_csv(tmp_path / "rhythm_people.csv", dtype={"fold": str})
    flipped = t.copy()
    k = (t.fold == "0").to_numpy()
    flipped.loc[k, "irregular"] = 1 - t.irregular[k]
    a, b = rhythm.evaluate(t)["people"], rhythm.evaluate(flipped)["people"]
    assert np.allclose(a.p[k], b.p[k]) and not np.allclose(a.p[~k], b.p[~k])
    assert len(m["coef"]) == len(m["features"]) == 4 and m["unclear_from"] <= m["irregular_from"]
    x = (t[m["features"]].to_numpy() - np.array(m["mean"])) / np.array(m["scale"])      # what the server computes from the plain numbers
    assert np.isfinite(1 / (1 + np.exp(-(x @ np.array(m["coef"]) + m["intercept"])))).all()


def test_sampling_shares(df):
    p = adult_train.people(df[df.fold != "community"])
    w = adult_train.sampling_weights(p.assign(ef=np.where(np.arange(len(p)) % 10 == 0, 0.45, p.ef)))
    assert w.sum() == pytest.approx(1)
    q = p.assign(ef=np.where(np.arange(len(p)) % 10 == 0, 0.45, p.ef))
    assert w[q.ef <= 0.40].sum() == pytest.approx(0.25) and w[(q.ef > 0.40) & (q.ef <= 0.5)].sum() == pytest.approx(0.15)


def test_loss_orders_the_ejection_fraction():
    ef = torch.tensor([0.30, 0.52, 0.70])
    steps = torch.stack([torch.tensor([float(e <= s) for s in EF_STEPS]) for e in ef])
    z = (ef - adult_train.EF_MEAN) / adult_train.EF_STD
    good = torch.cat([6 * (2 * steps - 1), z[:, None]], 1)
    assert adult_train.loss_fn(good, steps, z) < 0.4 * adult_train.loss_fn(-good, steps, z)


def test_network_and_children_weights_stay_compatible():
    a = AdultNet("cnn8").train()
    o = a.bag(torch.randn(2, 4, config.WINDOW))
    assert o.shape == (2, 6)
    names = set(HeartNet("cnn8").state_dict())
    assert {"pathology.weight", "murmur.weight", "defect.weight", "attn.weight", "rho"} <= names and "ef.weight" not in names


def test_head_is_fitted_without_the_judged_fold():
    rng = np.random.default_rng(0)
    n = 300
    low = (rng.random(n) < 0.15).astype(int)
    t = pd.DataFrame({"fold": rng.integers(0, 5, n).astype(str), "low": low, "ef": np.where(low, 0.3, 0.6), "logit_40": low * 2 + rng.normal(size=n),
                      "ef_pred": 0.6 - 0.1 * low + rng.normal(0, 0.05, n), "irregular": 0, "hr_ecg": 70.0, "main_id": 1})
    t = adult_eval.align(t, adult_eval.scales(t))
    a = adult_eval.crossfit(t)
    b = adult_eval.crossfit(t.assign(low=np.where(t.fold == "0", 1 - low, low)))
    assert np.allclose(a[a.fold == "0"].score, b[b.fold == "0"].score) and not np.allclose(a[a.fold == "1"].score, b[b.fold == "1"].score)
    assert adult_eval.report(a)["auroc"] > 0.85


def test_networks_on_different_scales_are_brought_together():
    """Found by the end-to-end test: every fold separated perfectly (AUROC 1.0), the pooled score was 0.75."""
    rng = np.random.default_rng(1)
    n = 200
    t = pd.DataFrame({"fold": np.arange(n) % 5, "low": (np.arange(n) // 5 % 8 == 0).astype(int)})
    t["fold"] = t.fold.astype(str)
    gain, shift = np.array([1, .1, 3, .5, 10]), np.array([0, -5, 2, 8, -1])
    k = t.fold.astype(int)
    truth = 2 * t.low + rng.normal(0, 0.6, n)
    t["logit_40"], t["ef_pred"] = truth * gain[k] + shift[k], 0.6 - 0.05 * truth * gain[k]
    t["ef"], t["irregular"], t["hr_ecg"], t["main_id"] = np.where(t.low == 1, 0.3, 0.6), 0, 70.0, 1
    raw = adult_eval.auroc(t.low.to_numpy(), t.logit_40.to_numpy())
    s = adult_eval.crossfit(adult_eval.align(t, adult_eval.scales(t)))
    assert raw < 0.8 < 0.95 < adult_eval.auroc(s.low.to_numpy(), s.score.to_numpy())
    flipped = t.assign(low=1 - t.low)                   # alignment never looks at the diagnosis
    assert adult_eval.scales(t) == adult_eval.scales(flipped)


def test_adult_end_to_end(root, tmp_path, monkeypatch):
    def call(mod, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, argv)])
        mod.main()

    for name in ("a", "b"):
        call(adult_train, "--root", root, "--out", tmp_path / name, "--backbone", "cnn4", "--epochs", 6 if name == "a" else 1, "--bags", 64, "--batch", 8,
             "--workers", 0, "--lr", 0.01, "--folds", 0, 1, "--seed", 1)
    call(adult_eval, "--root", root, "--runs", tmp_path / "a", tmp_path / "b", "--community", "--bootstrap", 10)
    r = json.loads((tmp_path / "a" / "metrics.json").read_text())
    assert r["oof"]["auroc"]["value"] > 0.8 and r["folds"] == 2 and "pulse 60-90 only" in r["subgroups"]
    best = (tmp_path / "best.txt").read_text()
    assert json.loads((tmp_path / best / "metrics.json").read_text())["community"]["people_without_low_ef"] == 8
    assert not (set(pd.read_csv(tmp_path / "a" / "fold0" / "oof.csv", dtype=str).fold) - {"0"})


def test_adult_distill_loss_parts():
    torch.manual_seed(2)
    out = torch.randn(4, len(EF_STEPS) + 1)
    steps, ef = (torch.rand(4, len(EF_STEPS)) > 0.5).float(), torch.randn(4)
    assert torch.allclose(distill.adult_distill_loss((out, out), steps, ef, alpha=0.0), adult_train.loss_fn(out, steps, ef))
    near, far = out + 0.1 * torch.randn_like(out), -out
    assert distill.adult_distill_loss((near, out), steps, ef, alpha=1.0) < distill.adult_distill_loss((far, out), steps, ef, alpha=1.0)
    student, teacher = AdultNet("cnn4").train(), AdultNet("cnn4").eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    x = torch.randn(2, len(adult.SITES), config.WINDOW)
    distill.adult_distill_loss(train.outputs(student, teacher, x), steps[:2], ef[:2]).backward()
    assert all(q.grad is not None for q in student.parameters() if q.requires_grad) and all(q.grad is None for q in teacher.parameters())


def test_adult_student_end_to_end(root, tmp_path, monkeypatch):
    def call(mod, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, argv)])
        mod.main()

    quick = ("--root", root, "--bags", 64, "--batch", 8, "--workers", 0, "--lr", 0.01, "--folds", 0, 1, "--seed", 1)
    teacher, student = tmp_path / "teacher", tmp_path / "student"
    call(adult_train, "--out", teacher, "--backbone", "cnn8", "--epochs", 6, *quick)
    call(distill, "--task", "adults", "--teacher", teacher, "--out", student, "--backbone", "cnn4", "--epochs", 6, *quick)
    assert json.loads((student / "fold1" / "done.json").read_text())["teacher"] == str(teacher)
    call(adult_eval, "--root", root, "--runs", student, "--community", "--bootstrap", 10)
    r = json.loads((student / "metrics.json").read_text())
    assert r["oof"]["auroc"]["value"] > 0.8 and r["community"]["people_without_low_ef"] == 8
    with pytest.raises(RuntimeError):       # a children's teacher cannot teach the adult student
        bad = tmp_path / "bad" / "fold0"
        bad.mkdir(parents=True)
        torch.save(HeartNet("cnn4").state_dict(), bad / "model.pt")
        (bad / "done.json").write_text(json.dumps({"backbone": "cnn4"}))
        distill.load_teacher(bad.parent, 0, torch.device("cpu"), AdultNet)
