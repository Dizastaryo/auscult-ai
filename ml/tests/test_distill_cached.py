"""cardio.distill_cached: the teacher answers once on clean crops, the student learns from noisy ones; no held-out person is heard."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import pytest
import torch

from cardio import distill_cached as dc
from cardio.config import BAG, IGNORE, WINDOW
from cardio.model import Frontend, HeartNet
from cardio.train import bags, sampling_weights


def _people(n: int = 10):
    rng, rows, signals = np.random.default_rng(0), [], {}
    for i in range(n):
        circor = i < n // 2
        ill = i % 2
        for k in range(2):
            r = f"p{i}_{k}"
            signals[r] = rng.normal(0, 1, WINDOW + 4000).astype(np.float32) * (1 + ill)
            rows.append(dict(rec_id=r, patient=f"p{i}", group=f"p{i}", dataset="circor" if circor else "zchsound", source="s", stratum="s",
                             location="AV", diagnosis="", fold=str(i % 2 if n > 4 else 0), patient_murmur=ill if circor else -1,
                             murmur=ill if circor else -1, pathology=ill, type=-1 if circor or not ill else i % 3, weight=1.0))
    return pd.DataFrame(rows), signals


def test_the_kept_bags_and_their_labels(tmp_path):
    df, signals = _people()
    b = bags(df)
    x, t, marks = dc.draw(b, signals, sampling_weights(b), 3, 0, tmp_path)
    assert x.shape == (3 * len(b), BAG, WINDOW) and list(t.patient[:len(b)]) == list(b.patient)
    assert t.mixed.any() and not t.mixed.all()
    assert (t.weight[t.mixed] == 0).all() and (t.type[t.mixed] == IGNORE).all() and (marks[t.mixed] == IGNORE).all()      # no label of its own
    clean = ~t.mixed.to_numpy()
    assert np.allclose(np.mean(np.asarray(x[clean], np.float64) ** 2, axis=2), 1, atol=0.02)
    (tmp_path / "again").mkdir()
    again, *_ = dc.draw(b, signals, sampling_weights(b), 3, 0, tmp_path / "again")
    assert np.array_equal(np.asarray(again), np.asarray(x))                                                               # the same on a restart


def test_the_student_hears_noise_and_gets_the_teachers_clean_answer(tmp_path):
    df, signals = _people(4)
    b = bags(df)
    x, t, marks = dc.draw(b, signals, sampling_weights(b), 1, 0, tmp_path)
    torch.manual_seed(0)
    teacher = HeartNet("cnn4").eval()
    answers = dc.ask(teacher, x)
    with torch.no_grad():
        ref = teacher.bag(torch.from_numpy(np.asarray(x[:2], np.float32)))
    assert np.allclose(answers[0][:2], ref[0], atol=1e-4) and np.allclose(answers[1][:2], ref[1], atol=1e-4)
    noise = [np.ones(WINDOW, np.float32)]
    item = dc.CachedBags(x, t, marks, answers, noise, 0, share=1.0, snr=(20.0, 20.0))[0]
    kept = np.asarray(x[0], np.float32)
    unit = kept / np.sqrt(np.mean(kept.astype(np.float64) ** 2, axis=1, keepdims=True))
    assert np.allclose(item[0].numpy() - unit, 0.1, atol=2e-3)                                                            # 20 dB below the heart
    assert np.isclose(item[1], answers[0][0]) and torch.equal(item[4], torch.from_numpy(marks[0]))
    quiet = dc.CachedBags(x, t, marks, answers, noise, 0, share=0.0, snr=(0.0, 20.0))[0]
    assert np.allclose(quiet[0].numpy(), kept)
    far = dc.CachedBags(x, t, marks, answers, [], 0, share=0.0, snr=(0.0, 20.0), device_share=1.0)[0]
    before, after = np.abs(np.fft.rfft(kept)), np.abs(np.fft.rfft(far[0].numpy()))
    strong = (before > 0.05 * before.max(axis=1, keepdims=True)).all(axis=0)                                              # away from division by nothing
    filters = after[:, strong] / before[:, strong]
    assert strong.sum() > 50 and np.allclose(filters, filters[0], rtol=0.02)                                              # one device for all points
    assert np.ptp(20 * np.log10(filters[0])) > 5
    assert np.isclose(far[1], answers[0][0])                                                                              # the plain answer


def test_a_fold_is_trained_without_its_held_out_people(tmp_path, monkeypatch):
    df, signals = _people()
    run = tmp_path / "teacher"
    (run / "fold0").mkdir(parents=True)
    torch.save(HeartNet("cnn4").state_dict(), run / "fold0/model.pt")
    (run / "fold0/done.json").write_text(json.dumps({"backbone": "cnn4"}))
    heard = []
    monkeypatch.setattr(dc, "augment", lambda s, rng: (heard.append(id(s)), s[:WINDOW])[1])
    a = argparse.Namespace(out=tmp_path / "answers", cache=tmp_path / "cache1", seed=0, repeats=1, teacher=run, answers=tmp_path / "answers",
                           noise_share=0.5, snr_low=0.0, snr_high=20.0, backbone="cnn4", no_pretrained=True, alpha=0.7, temperature=2.0, epochs=None,
                           device_share=0.5, hours=1.0, sessions=2, reserve=0.0, margin=0.0, bags=4, batch=2, min_epochs=1, max_epochs=3, lr=1e-3, workers=0)
    a.out.mkdir()
    dc.answer_fold(df, signals, 0, a)
    noise = [np.random.default_rng(1).normal(0, 1, 3000).astype(np.float32)]
    a.out, a.cache = tmp_path / "out", tmp_path / "cache2"             # another machine: only the answers are taken along
    now = time.time()
    (tmp_path / "out/fold0").mkdir(parents=True)
    (tmp_path / "out/fold0/plan.json").write_text('{"epochs": 3}')      # decided by an earlier session
    assert not dc.train_fold(df, signals, noise, 0, a, now - 3600)      # no time left: one epoch, then a pause
    assert (tmp_path / "out/fold0/last.pt").exists() and not (tmp_path / "out/fold0/done.json").exists()
    a.epochs, a.cache = None, tmp_path / "cache3"
    assert dc.train_fold(df, signals, noise, 0, a, now)                 # the next session goes on with the same schedule
    held = {id(signals[r]) for r in df.rec_id[df.fold == "0"]}
    assert heard and not held & set(heard)
    oof = pd.read_csv(tmp_path / "out/fold0/oof.csv")
    assert set(oof.patient) == set(df.patient[df.fold == "0"]) and np.isfinite(oof.logit).all()
    done = json.loads((tmp_path / "out/fold0/done.json").read_text())
    assert done["epochs"] == 3 and done["backbone"] == "cnn4" and (tmp_path / "out/fold0/model.pt").exists()


def test_answers_about_other_crops_are_refused(tmp_path):
    df, signals = _people(4)
    b = bags(df)
    x, t, _ = dc.draw(b, signals, sampling_weights(b), 1, 0, tmp_path)
    np.savez(tmp_path / "a.npz", bag=np.zeros(len(x)), murmur=np.zeros((len(x), BAG, 3)), type=np.zeros((len(x), 3)), sample=dc.sample(x), patient=t.patient.to_numpy(str))
    assert len(dc.read_answers(tmp_path / "a.npz", x, t)[0]) == len(x)
    with pytest.raises(RuntimeError, match="not the ones the teacher heard"):
        dc.read_answers(tmp_path / "a.npz", -np.asarray(x), t)


def test_the_fast_spectrum_is_the_same_in_training():
    f = Frontend(64).train()
    x = torch.randn(2, WINDOW)
    slow = f(x)
    f.fast = True
    assert torch.allclose(f(x), slow, atol=2e-3)
