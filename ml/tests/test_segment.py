"""Heart cycle segmentation: the semi-Markov decoder on sequences whose truth is known, the label readers, the metric."""
import numpy as np
import pytest

from cardio import segment as sg


def truth(cycle_frames, start_state=sg.DIA, start_left=20, seed=0, irregular=0.0, n=3000) -> np.ndarray:
    """A state per frame: S1 12, S2 10 frames; systole and diastole fill the beat (diastole varies by `irregular` share)."""
    rng = np.random.default_rng(seed)
    out, state, left = [], start_state, start_left
    while len(out) < n:
        out += [state] * left
        state = (state + 1) % 4
        if state == sg.S1:
            left = 12
        elif state == sg.SYS:
            left = 18
        elif state == sg.S2:
            left = 10
        else:
            left = max(8, int(round((cycle_frames - 40) * (1 + irregular * rng.uniform(-1, 1)))))
    return np.array(out[:n], dtype=np.int8)


def noisy_posteriors(states: np.ndarray, right: float = 0.55, seed: int = 1) -> np.ndarray:
    """What a decent frame model gives: the true state most likely, often not by much, with noise everywhere."""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(4), size=len(states)) * (1 - right)
    p[np.arange(len(states)), states] += right
    return p / p.sum(1, keepdims=True)


def scores(pred, ref):
    return {name: sg.f1(*sg.event_f1(pred, ref, which))["f1"] for name, which in (("S1", sg.S1), ("S2", sg.S2))}


@pytest.mark.parametrize("cycle", [50, 80, 120])          # 120, 75 and 50 beats a minute
def test_regular_rhythm_is_found_from_noisy_evidence(cycle):
    ref = truth(cycle)
    pred = sg.decode(noisy_posteriors(ref))
    s = scores(pred, ref)
    assert s["S1"] > 0.97 and s["S2"] > 0.97, s
    r = sg.rhythm_of(noisy_posteriors(ref))
    assert abs(r.cycle - cycle) <= 2
    info = sg.summary(pred)
    assert abs(info["bpm"] - 6000 / cycle) < 3 and info["rr_cv"] < 0.05


def test_irregular_rhythm_is_not_forced_into_a_regular_one():
    """Atrial fibrillation: diastole varies by +-60%. The second pass widens the spread of diastole and keeps the beats."""
    ref = truth(80, irregular=0.6, seed=3)
    post = noisy_posteriors(ref, right=0.5, seed=4)
    s = scores(sg.decode(post), ref)
    assert s["S1"] > 0.9 and s["S2"] > 0.9, s
    assert sg.summary(sg.decode(post))["rr_cv"] > 0.1


def test_a_recording_may_start_and_end_inside_any_state():
    for start in range(4):
        ref = truth(70, start_state=start, start_left=5, n=1203)
        pred = sg.decode(noisy_posteriors(ref, right=0.6, seed=start))
        assert (pred == ref).mean() > 0.9


def test_the_metric_counts_each_sound_once_within_60_ms():
    ref = truth(80, n=800)
    assert sg.event_f1(ref, ref, sg.S1)[0] == sg.event_f1(ref, ref, sg.S1)[2] > 0
    shifted = np.roll(ref, 5)                                      # 50 ms late: still found
    tp, n_pred, n_ref = sg.event_f1(shifted, ref, sg.S1)
    assert tp >= n_ref - 1
    late = np.roll(ref, 9)                                         # 90 ms late: missed
    assert sg.event_f1(late, ref, sg.S1)[0] == 0
    hidden = ref.copy()
    hidden[:400] = sg.IGNORE                                       # not annotated: not counted
    assert sg.event_f1(ref, hidden, sg.S1)[2] < sg.event_f1(ref, ref, sg.S1)[2]


def test_label_readers(tmp_path):
    tsv = tmp_path / "1_AV.tsv"
    tsv.write_text("0\t0.5\t0\n0.5\t0.62\t1\n0.62\t0.8\t2\n0.8\t0.9\t3\n0.9\t1.3\t4\n1.3\t2.0\t0\n")
    lab = sg.circor_labels(tsv, 200)
    assert (lab[:50] == sg.IGNORE).all() and (lab[50:62] == sg.S1).all() and (lab[62:80] == sg.SYS).all()
    assert (lab[80:90] == sg.S2).all() and (lab[90:130] == sg.DIA).all() and (lab[130:] == sg.IGNORE).all()

    from scipy.io import savemat
    rows = [(1, "diastole"), (400, "S1"), (640, "systole"), (1000, "S2"), (1200, "diastole"), (1600, "(N"), (2400, "N)"),
            (2400, "S1"), (2640, "systole")]
    cells = np.empty((len(rows), 2), dtype=object)
    for i, (start, name) in enumerate(rows):
        cells[i, 0], cells[i, 1] = np.array([[start]]), np.array([[np.array([name])]], dtype=object)
    savemat(tmp_path / "a.mat", {"state_ans": cells})
    lab = sg.physionet_labels(tmp_path / "a.mat", 150)
    assert (lab[20:32] == sg.S1).all() and (lab[32:50] == sg.SYS).all() and (lab[50:60] == sg.S2).all()
    assert (lab[80:120] == sg.IGNORE).all()                       # the noisy stretch
    assert (lab[120:132] == sg.S1).all() and (lab[132:] == sg.IGNORE).all()


def test_envelope_features_have_the_frame_rate():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000 * 7).astype(np.float32)
    f = sg.envelopes(x)
    assert f.shape == (700, 5) and np.isfinite(f).all()
    assert sg.with_context(f).shape == (700, 5 * 9)


def test_murmur_frames_follow_the_cardiologists_timing():
    import pandas as pd
    from cardio.segment_net import murmur_frames
    states = truth(80, n=400)
    patient = pd.Series({"Murmur": "Present", "Murmur locations": "MV+TV", "Systolic murmur timing": "Early-systolic",
                         "Diastolic murmur timing": float("nan")})
    m = murmur_frames(states, patient, "MV")
    for s, idx in sg.runs(states):
        if s == sg.SYS:
            assert m[idx[:9]].all() and not m[idx[9:]].any()          # 18 frames of systole: the first half
        else:
            assert not m[idx].any()
    assert not murmur_frames(states, patient, "AV").any()               # not heard at this point: no murmur frames
    unknown = patient.copy()
    unknown["Murmur"] = "Unknown"
    assert (murmur_frames(states, unknown, "MV") == sg.IGNORE).all()


def test_segnet_frames_and_long_recordings():
    import torch
    from cardio.segment_net import SegNet, loss_fn, posteriors
    torch.manual_seed(0)
    net = SegNet(width=8, hidden=8)
    x = torch.randn(2, 12000)
    s, m = net(x)
    assert s.shape == (2, 600, 4) and m.shape == (2, 600)
    y = torch.randint(0, 4, (2, 600))
    y[:, :50] = -1
    mm = torch.randint(0, 2, (2, 600)).float()
    mm[:, 100:] = -1
    loss = loss_fn(s, m, y, mm, torch.ones(4))
    loss.backward()
    assert torch.isfinite(loss)
    long = np.random.default_rng(0).standard_normal(2000 * 75).astype(np.float32)     # 75 s: three chunks with overlaps
    p, q = posteriors(net, long, torch.device("cpu"))
    assert p.shape == (7500, 4) and q.shape == (7500,) and np.allclose(p.sum(1), 1, atol=1e-4)


def test_training_crops_keep_children_first():
    from cardio.segment_net import CHILD_SHARE, CROP, HOP, crops
    frames = CROP // HOP
    child = {"x": np.zeros(CROP * 2, np.float32), "states": np.zeros(frames * 2, np.int8), "murmur": np.zeros(frames * 2, np.int8)}
    adult = {**child, "states": np.full(frames * 2, sg.SYS, np.int8), "murmur": np.full(frames * 2, sg.IGNORE, np.int8), "adult": True}
    x, y, m = crops([child, adult, adult, adult], 400, np.random.default_rng(0))
    share = float((y[:, 0] == sg.S1).float().mean())                    # child crops are all S1 here, adult ones systole
    assert abs(share - CHILD_SHARE) < 0.08
    assert (m[y[:, 0] == sg.SYS] == sg.IGNORE).all()                    # no murmur is learnt from the adults' recordings


def test_auscultation_takes_segnet_when_its_weights_are_there(tmp_path, monkeypatch):
    import torch
    from cardio.auscultation import Auscultation, SegNetEnsemble
    from cardio.segment_net import SegNet
    for k in range(2):
        d = tmp_path / "segnet" / f"fold{k}"
        d.mkdir(parents=True)
        torch.save(SegNet().state_dict(), d / "model.pt")
    a = Auscultation.load(tmp_path)
    assert isinstance(a.seg, SegNetEnsemble) and len(a.seg.nets) == 1             # one by default: the measured quality
    monkeypatch.setenv("HEARTAPI_SEGNETS", "2")
    assert len(Auscultation.load(tmp_path).seg.nets) == 2
    out = a({"r": np.random.default_rng(0).standard_normal(2000 * 8).astype(np.float32)}, child=True)
    assert set(out) == {"beats", "pulse_bpm", "rr_cv", "murmur_loud_probability", "clarity", "cycles", "recording_quality"}
    assert set(out["clarity"]) == {"r"} and out["recording_quality"] in ("good", "poor")      # cardio.quality, per recording
    assert Auscultation.load(tmp_path / "nothing") is None
