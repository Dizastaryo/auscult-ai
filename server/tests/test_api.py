"""The API end to end with small real networks, and the server's numbers checked against the evaluation code on real recordings."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from cardio import dsp
from cardio.config import SAMPLE_RATE, TYPES
from cardio.model import AdultNet, HeartNet
from heartapi.app import create_app
from heartapi.audio import decode
from heartapi.schemas import Quality
from heartapi.engine import BINS, RhythmModel, attention_map, window_starts

ROOT = Path(__file__).resolve().parents[2]
RHYTHM = ROOT / "runs" / "rhythm"
DATA = ROOT / "data"


def heart(seconds=20.0, bpm=72.0, sr=4000, jitter=0.0, noise=0.02, seed=0, murmur=False) -> np.ndarray:
    """S1 and S2 as short tone bursts; jitter > 0 makes the beat intervals irregular."""
    rng = np.random.default_rng(seed)
    x = noise * rng.standard_normal(int(seconds * sr))
    t, period = 0.1, 60 / bpm
    burst = lambda f, d: np.sin(2 * np.pi * f * np.arange(int(d * sr)) / sr) * np.hanning(int(d * sr))
    while t < seconds - 0.5:
        for at, f, amp in ((0.0, 50, 1.0), (0.3 * period, 70, 0.7)):
            i = int((t + at) * sr)
            b = amp * burst(f, 0.08)
            x[i:i + len(b)] += b[:len(x) - i]
        if murmur:
            i, d = int((t + 0.06) * sr), int(0.2 * period * sr)
            x[i:i + d] += 0.3 * rng.standard_normal(min(d, len(x) - i))
        t += period * (1 + jitter * rng.uniform(-1, 1))
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


def wav(x: np.ndarray, sr=4000, fmt="WAV") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, sr, format=fmt, subtype="PCM_16")
    return buf.getvalue()


def save_folds(run: Path, cls, n=2):
    for k in range(n):
        d = run / f"fold{k}"
        d.mkdir(parents=True)
        torch.manual_seed(k)
        torch.save({n: v.half() for n, v in cls("cnn4").state_dict().items()}, d / "model.pt")
        (d / "done.json").write_text(json.dumps({"backbone": "cnn4", "epochs": 1}))


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("models")
    run = root / "children" / "m2d_zoom"
    save_folds(run, HeartNet)
    (run / "metrics.json").write_text(json.dumps({"calibration": {"a": 1.0, "b": 0.0, "main": 0.5, "low": 0.3, "high": 0.7},
                                                  "oof": {"datasets": {"zchsound": {"auroc": {"value": 0.967}}}}}))
    (run / "types.json").write_text(json.dumps({"named_defects": ["VSD", "ASD"]}))
    (root / "adults" / "rhythm").mkdir(parents=True)
    if (RHYTHM / "rhythm_model.json").exists():
        (root / "adults" / "rhythm" / "rhythm_model.json").write_text((RHYTHM / "rhythm_model.json").read_text())
    else:
        (root / "adults" / "rhythm" / "rhythm_model.json").write_text(json.dumps({
            "features": ["best", "second", "typical", "salience"], "mean": [0.76, 0.70, 0.67, 1.97], "scale": [0.19, 0.2, 0.2, 0.39],
            "coef": [-1.29, -1.11, -1.6, 1.04], "intercept": -3.2, "unclear_from": 0.53, "irregular_from": 0.85, "pulse_strength": 0.4}))
    pump = root / "adults" / "pump" / "cnn"
    save_folds(pump, AdultNet)
    (pump / "metrics.json").write_text(json.dumps({"head": {"mean": [0, 0], "scale": [1, 1], "coef": [1.0, -1.0], "intercept": 0.0,
                                                            "main": 0.5, "low": 0.3, "high": 0.7},
                                                   "scales": {"0": {"logit_40": [0, 1], "ef_pred": [0.58, 0.1]}, "1": {"logit_40": [0, 1], "ef_pred": [0.58, 0.1]}},
                                                   "oof": {"auroc": {"value": 0.8}}}))
    return root


@pytest.fixture(scope="module")
def client(models):
    with TestClient(create_app(models, api_key="")) as c:
        yield c


def post(client, age_months, *files, **form):
    return client.post("/v1/analyses", data={"age_months": str(age_months), **form},
                       files=[("files", (f"r{i}.wav", f, "audio/wav")) for i, f in enumerate(files)])


# ---- answers

def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    i = client.get("/v1/info").json()
    assert i["answers"] == {"child": True, "adult_rhythm": True, "adult_pump": True}
    assert i["models"]["children"] == "children/m2d_zoomx2" and i["measured_quality"]["children"]["zchsound"]["auroc"] == 0.967


def test_child_analysis(client):
    r = post(client, 60, wav(heart(murmur=True)), wav(heart(seed=1)), sites="PV,MV", symptoms="poor_feeding_or_growth")
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["branch"] == "child" and a["reliability"] == "normal" and a["adult"] is None and not a["urgent"]
    c = a["child"]
    assert c["verdict"] in {"no_signs", "unclear", "signs"} and 0 <= c["score"] <= 1 and 0 <= c["murmur_probability"] <= 1
    assert (c["defect"] is None) == (c["verdict"] != "signs")
    if c["defect"]:
        assert c["defect"]["code"] in {"VSD", "ASD", "other"}
    assert [x["site"] for x in a["recordings"]] == ["PV", "MV"]
    for rec in a["recordings"]:
        assert rec["used"] and rec["quality"] == ["ok"] and rec["sample_rate"] == 4000 and rec["duration_s"] == 20.0
        assert len(rec["attention"]) == BINS and max(rec["attention"]) == 1.0


def test_the_average_heartbeat_belongs_to_its_recording(client, monkeypatch):
    """The picture of one beat goes to the recording it was made from, not into the person's summary; a noisy recording has none."""
    beat = {"curve": [0.5] * 120, "murmur": [0.1] * 120, "s1_end": 0.2, "s2_start": 0.5, "s2_end": 0.7, "cycle_ms": 560, "beats": 30}

    class Heard:
        name, metrics = "auscultation", {}

        def __call__(self, usable, child):
            assert list(usable) == ["r0", "r1"] and child
            return {"beats": 34, "pulse_bpm": 107.0, "rr_cv": 0.04, "murmur_loud_probability": None, "clarity": {"r0": 0.2, "r1": 0.9},
                    "cycles": {"r0": None, "r1": beat}, "recording_quality": "good"}

    monkeypatch.setattr(client.app.state.engine, "auscultation", Heard())
    r = post(client, 60, wav(heart()), wav(heart(seed=1)), sites="PV,MV")
    assert r.status_code == 200, r.text
    a = r.json()
    assert [x["cycle"] for x in a["recordings"]] == [None, beat] and a["heard"]["beats"] == 34 and "cycles" not in a["heard"]


def test_adult_regular_rhythm_and_pulse(client):
    r = post(client, 55 * 12, *[wav(heart(bpm=72, seed=s)) for s in range(4)], sites="AV,PV,TV,MV")
    a = r.json()
    assert r.status_code == 200 and a["branch"] == "adult" and a["reliability"] == "normal" and a["child"] is None
    assert a["adult"]["rhythm"]["verdict"] == "regular"
    assert abs(a["adult"]["pulse"]["bpm"] - 72) <= 3 and a["adult"]["pulse"]["flag"] is None
    assert a["adult"]["pump"]["verdict"] in {"no_signs", "unclear", "signs"} and 0.05 <= a["adult"]["pump"]["ef_estimate"] <= 0.85


def test_adult_slow_pulse_flag(client):
    a = post(client, 60 * 12, wav(heart(bpm=44, seconds=30))).json()
    assert a["adult"]["rhythm"]["verdict"] == "regular" and a["adult"]["pulse"]["flag"] == "slow"


def test_irregular_rhythm_is_not_called_regular(client):
    a = post(client, 70 * 12, *[wav(heart(bpm=95, jitter=0.35, seed=s)) for s in range(4)]).json()
    assert a["adult"]["rhythm"]["verdict"] in {"irregular", "unclear"} and a["adult"]["pulse"]["bpm"] is None


@pytest.mark.parametrize("months, branch, reliability", [(3, "child", "normal"), (14 * 12, "child", "normal"), (16 * 12, "child", "limited"),
                                                         (18 * 12, "adult", "limited"), (40 * 12, "adult", "normal")])
def test_age_routing(client, months, branch, reliability):
    a = post(client, months, wav(heart())).json()
    assert (a["branch"], a["reliability"]) == (branch, reliability)


def test_urgent_symptoms_and_flac_and_stereo(client):
    x = heart(sr=8000)
    r = post(client, 50 * 12, wav(np.stack([x, x], 1), sr=8000, fmt="FLAC"), symptoms="palpitations,chest_pain,chest_pain")
    a = r.json()
    assert r.status_code == 200 and a["urgent"] and a["urgent_reasons"] == ["chest_pain"]


def test_bad_recordings_are_reported_not_used(client):
    a = post(client, 60, wav(heart()), wav(heart(seconds=3)), wav(np.zeros(4000 * 10, np.float32))).json()
    assert [r["used"] for r in a["recordings"]] == [True, False, False]
    assert a["recordings"][1]["quality"] == ["too_short"] and a["recordings"][2]["quality"] == ["silent"]


def test_clipped_recording(client):
    x = np.clip(heart() * 20, -1, 1)
    a = post(client, 60, wav(heart()), wav(x)).json()
    assert a["recordings"][1]["quality"] == ["clipped"] and not a["recordings"][1]["used"]


def sounds_that_are_not_a_heart(sr=8000, seconds=12, seed=0) -> dict:
    """Noise, a tone, and a voice: a pitch gliding around 140 Hz with its harmonics, in syllables with pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(sr * seconds) / sr
    phase = 2 * np.pi * np.cumsum(140 + 20 * np.sin(2 * np.pi * 0.7 * t)) / sr
    voice = sum(np.sin(k * phase) / k for k in range(1, 12)) * (np.sin(2 * np.pi * 2.5 * t) > 0)
    out = {"no_beats": rng.standard_normal(len(t)), "voice": voice, "tone": np.sin(2 * np.pi * 150 * t)}
    return {k: (0.3 * x / np.abs(x).max()).astype(np.float32) for k, x in out.items()}


def test_sounds_that_are_not_a_heart_are_turned_away(client):
    """A voice, a tone and a noise without beats are not analysed (audio.heart_check); a heart is, also with an irregular rhythm
    or a murmur. Only noise: the analysis is refused with its own code."""
    for why, x in sounds_that_are_not_a_heart().items():
        d = decode(wav(x, sr=8000))
        assert Quality.not_heart in d.quality and not d.usable and d.not_heart == ("voice" if why == "tone" else why), why
    for x in [heart(), heart(jitter=0.35, seed=4), heart(murmur=True, seed=5)]:
        d = decode(wav(x))
        assert Quality.not_heart not in d.quality and d.usable
    r = post(client, 50 * 12, wav(sounds_that_are_not_a_heart()["no_beats"], sr=8000))
    assert (r.status_code, r.json()["error"]["code"]) == (422, "not_heart")
    a = post(client, 50 * 12, wav(heart()), wav(sounds_that_are_not_a_heart()["voice"], sr=8000)).json()
    assert [r["used"] for r in a["recordings"]] == [True, False] and a["recordings"][1]["quality"] == ["not_heart"]


def encode(x: np.ndarray, sr: int, kind: str) -> bytes:
    """A recording as a phone or a stethoscope app saves it: M4A (AAC), MP3, Opus."""
    import av
    container, codec = {"m4a": ("ipod", "aac"), "mp3": ("mp3", "libmp3lame"), "opus": ("ogg", "libopus")}[kind]
    rate = 48000 if kind == "opus" else sr
    if rate != sr:
        from scipy.signal import resample_poly
        x = resample_poly(x, rate, sr)
    x = (0.7 * x / np.abs(x).max()).astype(np.float32)
    out = io.BytesIO()
    with av.open(out, mode="w", format=container) as box:
        st = box.add_stream(codec, rate=rate)
        st.layout = "mono"
        for i in range(0, len(x), 1024):
            fr = av.AudioFrame.from_ndarray(x[i:i + 1024].reshape(1, -1), format="flt", layout="mono")
            fr.sample_rate = rate
            for packet in st.encode(fr):
                box.mux(packet)
        for packet in st.encode(None):
            box.mux(packet)
    return out.getvalue()


@pytest.mark.parametrize("kind", ["m4a", "mp3", "opus"])
def test_phone_formats_are_read_with_a_warning(client, kind):
    """Lossy formats are read (libsndfile or FFmpeg), analysed, and marked compressed; a file in an unknown container is not audio."""
    d = decode(encode(heart(sr=44100), 44100, kind))
    assert d.usable and Quality.compressed in d.quality and abs(d.duration - 20) < 0.2
    a = post(client, 60, encode(heart(sr=44100), 44100, kind)).json()
    assert a["recordings"][0]["used"] and "compressed" in a["recordings"][0]["quality"]


# ---- refusals: every one in the same shape, with a code the app can translate

@pytest.mark.parametrize("months, files, form, status, code", [
    (1, None, {}, 422, "age_not_supported"),
    (60, [b"not audio at all"], {}, 422, "unreadable_audio"),
    (60, ["short"], {}, 422, "no_usable_recording"),
    (60, ["lowrate"], {}, 422, "sample_rate_too_low"),
    (60, ["long"], {}, 422, "too_long"),
    (60, ["ok"] * 5, {}, 422, "file_count"),
    (60, ["ok", "ok"], {"sites": "AV"}, 422, "sites_mismatch"),
    (60, ["ok", "ok"], {"sites": "AV,AV"}, 422, "sites_repeated"),
    (60, ["ok"], {"sites": "XX"}, 422, "bad_value"),
    (60, ["ok"], {"symptoms": "headache"}, 422, "bad_value"),
])
def test_refusals(client, months, files, form, status, code):
    make = {"ok": lambda: wav(heart()), "short": lambda: wav(heart(seconds=2)), "lowrate": lambda: wav(heart(sr=1000), sr=1000),
            "long": lambda: wav(heart(seconds=125, sr=2000), sr=2000)}
    data = [make[f]() if isinstance(f, str) else f for f in (files or ["ok"])]
    r = post(client, months, *data, **form)
    assert (r.status_code, r.json()["error"]["code"]) == (status, code), r.text
    assert r.json()["error"]["message"]


def test_missing_fields_use_the_error_shape(client):
    r = client.post("/v1/analyses", data={"age_months": "60"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_request" and "files" in r.json()["error"]["message"]


def test_api_key(models):
    with TestClient(create_app(models, api_key="secret")) as c:
        assert c.get("/v1/info").status_code == 401 and c.get("/v1/info").json()["error"]["code"] == "unauthorized"
        assert c.get("/v1/info", headers={"x-api-key": "secret"}).status_code == 200
        assert c.get("/health").status_code == 200


def test_missing_models(tmp_path, models):
    (tmp_path / "adults").mkdir()
    import shutil
    shutil.copytree(models / "adults" / "rhythm", tmp_path / "adults" / "rhythm")
    with TestClient(create_app(tmp_path, api_key="")) as c:
        assert c.get("/v1/info").json()["answers"] == {"child": False, "adult_rhythm": True, "adult_pump": False}
        assert post(c, 60, wav(heart())).json()["error"]["code"] == "model_not_loaded"
        assert post(c, 50 * 12, wav(heart())).json()["adult"]["pump"]["verdict"] == "not_available"


def test_two_runs_are_refused(tmp_path, models):
    import shutil
    shutil.copytree(models / "children" / "m2d_zoom", tmp_path / "children" / "m2d_zoom")
    shutil.copytree(models / "children" / "m2d_zoom", tmp_path / "children" / "b0")
    with pytest.raises(RuntimeError, match="several trained runs"):
        with TestClient(create_app(tmp_path, api_key="")):
            pass


# ---- pieces

@pytest.mark.parametrize("seconds", [3.0, 5.0, 12.3, 20.0, 61.0])
def test_window_starts_match_dsp(seconds):
    n = int(seconds * SAMPLE_RATE)
    assert len(window_starts(n)) == len(dsp.windows(np.zeros(n, np.float32)))


def test_attention_lands_where_the_window_listened():
    n = 20 * SAMPLE_RATE
    w = len(window_starts(n))
    att = np.full((w, 50), 0.01)
    att[2, 10] = 1.0          # window 2 starts at 5 s; frame 10 of 50 is ~1.05 s into it
    m = attention_map(att, n)
    assert int(np.argmax(m)) == int((5.0 + 10.5 / 50 * 5) / 20 * BINS)


def test_defect_naming_rule():
    """A defect the model cannot name reliably comes out as "other"."""
    from heartapi.engine import Children
    from cardio import metrics
    named = Children("x", [], {}, ["VSD", "ASD"], {}).named
    assert all((k if k in named else "other") in {"VSD", "ASD", "other"} for k in TYPES) and "PDA" not in named
    assert {"logit", "p_present", "p_unknown", *(f"p_{k}" for k in TYPES)} <= {"logit", *metrics.PROBS}


@pytest.mark.skipif(not (RHYTHM / "rhythm_people.csv").exists() or not (DATA / "adult_manifest.csv").exists(), reason="needs the adult data")
def test_rhythm_matches_the_evaluation_on_real_people():
    """For real people the server computes exactly the features the evaluation computed, and a probability close to the evaluation's
    (that one came from models fitted without the person, the server's from all people)."""
    from cardio import rhythm
    m = RhythmModel.load(RHYTHM)
    man = pd.read_csv(DATA / "adult_manifest.csv", dtype={"fold": str, "patient": str})
    people = pd.read_csv(RHYTHM / "rhythm_people.csv", index_col=0, dtype={"fold": str})
    people.index = people.index.astype(str)
    picked = list(people[people.irregular == 1].index[:5]) + list(people[people.irregular == 0].index[:5])
    for person in picked:
        signals = {k: np.load(DATA / "cache" / (k.replace("/", "__") + ".npy")) for k in man[man.patient == person].rec_id}
        f = rhythm.person_features(pd.DataFrame([{"patient": "p", **rhythm.sound_rhythm(x)} for x in signals.values()])).iloc[0]
        want = people.loc[person]
        for c in ("best", "second", "typical", "salience", "bpm"):
            assert f[c] == pytest.approx(want[c], rel=1e-6, abs=1e-9), (person, c)
        r, _ = m(signals)
        assert abs(r.probability - want.p) < 0.15, (person, r.probability, want.p)


def test_number_of_networks(models, monkeypatch):
    monkeypatch.setenv("HEARTAPI_NETWORKS", "1")
    with TestClient(create_app(models, api_key="")) as c:
        assert c.get("/v1/info").json()["models"]["children"] == "children/m2d_zoomx1"
        assert post(c, 60, wav(heart())).status_code == 200


def test_compiled_networks_answer_the_same(models, monkeypatch):
    """The server compiles the networks for the CPU and shares one spectrogram between the folds; the numbers must not change."""
    from heartapi.engine import Engine
    signals = {f"r{i}": heart(murmur=i == 0, seed=i) for i in range(2)}
    monkeypatch.setenv("HEARTAPI_OPTIMIZE", "0")
    plain = Engine.load(models)
    monkeypatch.setenv("HEARTAPI_OPTIMIZE", "1")
    fast = Engine.load(models)
    a, att_a = plain.child(signals)
    b, att_b = fast.child(signals)
    assert a.verdict == b.verdict and abs(a.score - b.score) < 1e-3 and abs(a.murmur_probability - b.murmur_probability) < 1e-3
    assert np.allclose(att_a["r0"], att_b["r0"], atol=1e-3)
    pa, pb = plain.adult(signals).pump, fast.adult(signals).pump
    assert pa.verdict == pb.verdict and abs((pa.score or 0) - (pb.score or 0)) < 1e-3


def test_a_guarantee_next_to_a_model_decides_its_zone(models, tmp_path):
    """conformal.json (cardio.conformal --export) decides the zone instead of the model's own thresholds."""
    import shutil
    from heartapi.engine import conformal_zone
    from heartapi.schemas import Zone
    c = {"signs_from": 0.2, "none_until": 0.6}
    assert [conformal_zone(s, c) for s in (0.1, 0.4, 0.7)] == [Zone.no_signs, Zone.unclear, Zone.signs]
    gap = {"signs_from": 0.6, "none_until": 0.2}
    assert conformal_zone(0.4, gap) == Zone.unclear                    # between the classes: neither answer is safe
    root = tmp_path / "models"
    shutil.copytree(models, root)
    for run in [*root.glob("children/*"), *root.glob("adults/pump/*")]:
        (run / "conformal.json").write_text(json.dumps({"alpha": 0.05, "signs_from": 0.0, "none_until": 1.0}))   # both always possible
    with TestClient(create_app(root, api_key="")) as c:
        child = post(c, 60, wav(heart())).json()
        adult = post(c, 50 * 12, wav(heart())).json()
    assert child["child"]["verdict"] == "unclear" and adult["adult"]["pump"]["verdict"] == "unclear"


def test_under_forty_the_pumping_function_is_not_judged_by_the_sound(client):
    """ml/docs/adult_valve.md: the adult models alarmed one in five healthy people of about 22."""
    young, older = (post(client, years * 12, wav(heart())).json()["adult"] for years in (22, 60))
    assert young["pump"] == {"verdict": "not_available", "score": None, "ef_estimate": None, "reason": "under_40"}
    assert older["pump"]["verdict"] != "not_available" and older["pump"]["reason"] is None
    assert young["rhythm"]["verdict"] == "regular" and young["pulse"]["bpm"] == older["pulse"]["bpm"]          # the rest is as it was


def test_an_uneven_rhythm_under_forty_is_unclear_not_an_alarm():
    from heartapi.analysis import judged_for_age
    from heartapi.clinical import Urgency, need
    from heartapi.schemas import AdultResult, Pulse, Pump, Rhythm, Zone
    r = AdultResult(rhythm=Rhythm(verdict="irregular", probability=0.8), pulse=Pulse(bpm=None, flag=None), pump=Pump(verdict=Zone.signs, score=0.7))
    assert judged_for_age(r, 40) == r
    a = judged_for_age(r, 22)
    assert a.rhythm.verdict == "unclear" and a.rhythm.probability == 0.8 and a.pump.verdict == Zone.not_available
    brief = {"verdict": "unclear", "adult": {"pumping_function": "not_available", "rhythm": "unclear"}}
    assert need(False, brief, [], []).urgency == Urgency.routine                                      # first: record again
    assert "ecg" in need(False, brief, ["palpitations"], []).tests and need(False, brief, ["palpitations"], []).urgency == Urgency.weeks
    assert "ecg" in need(False, brief, [], [], repeated_unclear=True).tests
