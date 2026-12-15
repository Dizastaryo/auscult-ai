"""The heart-sound foundation model (cardio.foundation) and its linear evaluation (cardio.probe)."""
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from cardio import foundation as fd
from cardio.model import M2D


def _wav(path, seconds, seed, sr=2000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.random.default_rng(seed).normal(0, 0.1, int(seconds * sr)).astype(np.float32), sr)
    return path


def test_the_corpus_never_holds_a_locked_test_recording_or_its_copy(tmp_path):
    root, work = tmp_path / "data", tmp_path / "work"
    work.mkdir()
    dev, test = _wav(root / "circor" / "dev.wav", 6, 1), _wav(root / "circor" / "test.wav", 6, 2)
    copy = root / "physionet2016" / "training-a" / "a0001.wav"            # the locked recording again, under another name
    copy.parent.mkdir(parents=True)
    copy.write_bytes(test.read_bytes())
    _wav(root / "physionet2016" / "training-a" / "a0002.wav", 5, 3)
    _wav(root / "physionet2016" / "validation" / "a0002.wav", 5, 3)     # PhysioNet's own copies are never read
    _wav(root / "bmdhs" / "BMD-HS-Dataset-x" / "train" / "N_001.wav", 4, 4)
    _wav(root / "physionet2016" / "training-b" / "b0001.wav", 1, 5)      # under 2 s: dropped
    cols = dict(source="", patient="p", group="g", location="", diagnosis="", murmur=-1, patient_murmur=-1, pathology=0, type=-1, weight=1.0,
                stratum="")
    pd.DataFrame([dict(rec_id="circor/dev", path=str(dev), dataset="circor", fold="0", **cols),
                  dict(rec_id="circor/test", path=str(test), dataset="circor", fold="test", **cols)]).to_csv(root / "manifest.csv", index=False)
    t = fd.build_corpus(root, work)
    assert sorted(t.rec_id) == ["bmdhs/N_001", "circor/dev", "physionet2016/a0002"]
    audio = np.load(work / "corpus.npy")
    assert len(audio) == t.length.sum()
    for r in t.itertuples():                                              # every piece at unit power
        assert abs(np.mean(audio[r.start:r.start + r.length].astype(np.float64) ** 2) - 1) < 0.01


def _authors_layout(duo: fd.Duo) -> dict:
    """Our Duo's weights written the way the M2D checkpoint stores them: one input channel, positions of a 5 x 38 grid."""
    out = {}
    for k, v in duo.state_dict().items():
        if k.startswith("offline_predictor"):
            continue
        name = k[4:] if k.startswith("vit.") else k
        if name == "patch_embed.proj.weight":
            v = v[:, :1] * 3
        if name in ("pos_embed", "decoder_pos_embed"):
            d = v.shape[-1]
            grid = torch.randn(1, 5, 38, d)
            grid[:, :, :31] = v[:, 1:].reshape(1, 5, 31, d)
            v = torch.cat([v[:, :1], grid.reshape(1, 190, d)], dim=1)
        out[name] = v.clone()
    return out


def test_the_authors_checkpoint_loads_exactly_and_training_keeps_the_teacher():
    torch.manual_seed(0)
    source = fd.Duo(depth=1, decoder_depth=1)
    with torch.no_grad():
        for p in source.parameters():
            p.normal_(0, 0.02)
        source.vit.patch_embed.proj.weight.copy_(source.vit.patch_embed.proj.weight[:, :1].repeat(1, 3, 1, 1))
    duo = fd.Duo(depth=1, decoder_depth=1)
    duo.load_m2d(_authors_layout(source))
    mine, theirs = duo.state_dict(), source.state_dict()
    for k in mine:
        if not k.startswith("offline_predictor"):
            assert torch.allclose(mine[k], theirs[k], atol=1e-6), k
    teacher = duo.teacher()
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    target0 = [p.clone() for p in duo.target_blocks.parameters()]
    opt = torch.optim.AdamW(fd.param_groups(duo), lr=1e-3)
    views = torch.randn(2, 3, 80, fd.FRAMES)
    for _ in range(2):
        loss, l_m2d, l_off, spread = duo(views + 0.1 * torch.randn_like(views), fd.teacher_frames(teacher, views))
        assert torch.isfinite(loss) and 0 <= float(l_m2d) <= 4 and 0 <= float(l_off) <= 4
        opt.zero_grad()
        loss.backward()
        opt.step()
        duo.update_target(0.9)
    assert all(torch.equal(before[k], v) for k, v in teacher.state_dict().items())           # the offline teacher never moves
    assert not torch.equal(target0[0], next(duo.target_blocks.parameters()))                 # the target follows the online network
    assert duo.vit.pos_embed.grad is None and duo.decoder_pos_embed.grad is None            # positions stay fixed, as in M2D


def test_the_heart_encoder_drops_into_the_childrens_network(tmp_path):
    duo = fd.Duo(depth=1, decoder_depth=1)
    torch.save({"model": fd.encoder_state(duo.vit), "view_mean": [0.0] * 3, "view_std": [1.0] * 3}, tmp_path / "encoder.pth")
    net = M2D(3, 1, tmp_path / "encoder.pth")                       # three channels already: not repeated again
    assert torch.equal(net.vit.patch_embed.proj.weight, duo.vit.patch_embed.proj.weight)
    assert net(torch.randn(1, 3, 80, 500)).shape == (1, 768, 5, 31)
    audioset = {k: v for k, v in _authors_layout(duo).items() if not k.startswith(("target_", "decoder_", "mask_token"))}
    torch.save({"model": audioset}, tmp_path / "audioset.pth")
    assert M2D(3, 1, tmp_path / "audioset.pth").vit.patch_embed.proj.weight.shape[1] == 3


def test_frames_follow_the_patch_order_of_the_vit():
    f, t = fd.GRID
    tokens = torch.arange(f * t, dtype=torch.float32).repeat_interleave(2).reshape(1, f * t, 2)
    frames = fd.to_frames(tokens)
    assert frames.shape == (1, t, f * 2)
    assert frames[0, 3].tolist() == [v for k in range(f) for v in (k * t + 3,) * 2]       # time step 3 = patches (0,3), (1,3), ...


def test_schedule_and_budgets():
    peak = 1.5e-4
    assert fd.schedule(0.0, peak)[0] == 0 and abs(fd.schedule(fd.WARMUP, peak)[0] - peak) < 1e-12
    assert fd.schedule(0.999999, peak)[0] < 1e-9
    assert fd.schedule(0.0, peak)[1] == fd.EMA[0] and abs(fd.schedule(1.0, peak)[1] - fd.EMA[1]) < 1e-12
    assert fd.progress(100, 1000, 0.0, 1.0) == 0.1 and fd.progress(100, 1000, 1800.0, 1.0) == 0.5


def test_mixing_keeps_the_power_shares():
    g = torch.Generator().manual_seed(0)
    clean, noise = 3 * torch.randn(4, 40000, generator=g), torch.randn(4, 40000, generator=g)
    eta = torch.tensor([0.0, 0.1, 0.2, 0.3])
    x = fd.mix(clean, noise, eta)
    assert torch.allclose(x.pow(2).mean(dim=1), torch.ones(4), atol=0.03)
    assert torch.allclose(x[0], clean[0] / clean[0].pow(2).mean().sqrt(), atol=1e-5)


def test_views_are_what_the_childrens_network_sees():
    v = fd.Views([0.0] * 3, [1.0] * 3)
    v.train()                                                       # stays in the inference path
    x = torch.randn(2, 10000)
    out = v(x)
    assert out.shape == (2, 3, 80, fd.FRAMES) and not v.training
    ref = v.frontend.__class__(80).eval()
    assert torch.allclose(out, ref(x)[:, :, :, :fd.FRAMES], atol=1e-3)


def test_the_probe_classifies_out_of_fold_and_compares_in_pairs():
    from cardio import probe
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 60)
    fold = np.repeat(np.arange(5), 24)
    good = rng.normal(0, 1, (120, 20)) + y[:, None]                 # informative features
    bad = rng.normal(0, 1, (120, 20))
    p_good = probe.out_of_fold(good, y, fold, {"noisy": good + rng.normal(0, 3, good.shape)})
    p_bad = probe.out_of_fold(bad, y, fold)["clean"]
    r = probe.bootstrap(y, {"bad": p_bad, "good": p_good["clean"]}, np.arange(120), 200)
    assert r["auroc"]["good"]["value"] > 0.9 > 0.7 > r["auroc"]["bad"]["value"]
    assert r["difference"]["good - bad"]["ci95"][0] > 0 and r["difference"]["good - bad"]["share_not_better"] == 0
    assert probe.score(y, p_good["noisy"]) < r["auroc"]["good"]["value"]
    track = probe.noise_track("circor/1_AV", 5000, [np.ones(700, np.float32), -np.ones(300, np.float32)])
    assert len(track) == 5000 and abs(np.mean(track ** 2) - 1) < 1e-4
    assert np.array_equal(track, probe.noise_track("circor/1_AV", 5000, [np.ones(700, np.float32), -np.ones(300, np.float32)]))


def test_denoising_distillation_gives_the_teacher_the_clean_crop():
    from cardio.config import BAG, WINDOW
    from cardio.distill import NoisyBags
    from cardio.train import outputs
    b = pd.DataFrame({"patient": ["p"], "dataset": ["circor"], "stratum": ["s"], "pathology": [1], "weight": [1.0], "type": [-1],
                      "recs": [["r"]], "murmurs": [[1]]})
    signals = {"r": np.random.default_rng(0).normal(0, 1, 3 * WINDOW).astype(np.float32)}
    x, *_ = NoisyBags(b, signals, 0, [np.ones(WINDOW, np.float32)], share=1.0, snr=(20.0, 20.0))[0]
    assert x.shape == (2, BAG, WINDOW)
    for j in range(BAG):                                            # noisy = clean at unit power + noise 20 dB lower
        assert np.allclose(x[1, j].numpy() - fd.unit(x[0, j].numpy()), 0.1, atol=1e-4)

    class Spy(torch.nn.Module):
        def bag(self, v):
            self.seen = v
            return v.sum()
    student, teacher = Spy(), Spy()
    outputs(student, teacher, x[None])
    assert torch.equal(student.seen, x[None, 1]) and torch.equal(teacher.seen, x[None, 0])


def test_noise_is_taken_from_noise_folders_only(tmp_path):
    from cardio.noise_eval import clips
    _wav(tmp_path / "circor" / "5-1000_AV.wav", 1, 1)                # a heart recording, even with a held-out-like name
    _wav(tmp_path / "esc50" / "ESC-50-x" / "audio" / "5-1-A-1.wav", 1, 2)
    _wav(tmp_path / "esc50" / "ESC-50-x" / "audio" / "1-1-A-1.wav", 1, 3)
    _wav(tmp_path / "fsdd" / "f" / "recordings" / "0_lucas_0.wav", 1, 4)
    _wav(tmp_path / "fsdd" / "f" / "recordings" / "0_theo_0.wav", 1, 5)
    assert len(clips(tmp_path, "test")) == 2 and len(clips(tmp_path, "train")) == 2
