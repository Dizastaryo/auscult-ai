"""cardio.challenge (the official 2022 metrics) and cardio.adult_valve (adult valve disease on frozen features)."""
import argparse

import numpy as np
import pandas as pd

from cardio import adult_valve as av
from cardio import challenge as ch


def test_the_challenge_cost_by_hand():
    y, sent = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])           # one found, one missed, one false alarm of four
    expert = 25 + 397 * 0.5 - 1718 * 0.25 + 11296 * 0.0625             # per patient, half of them referred
    assert abs(ch.challenge_cost(y, sent) - (10 + expert + 10000 / 4 + 50000 / 4)) < 1e-6
    assert ch.challenge_cost(y, y) < ch.challenge_cost(y, sent)


def test_people_with_the_same_recording_are_one_group():
    t = pd.DataFrame({"patient": ["a", "b", "c", "a"]})
    g = av.linked(t, ["1", "2", "3", "2"])                             # a and b share recording 2
    assert g[0] == g[1] == g[3] != g[2]


def test_windows_cover_short_and_long_recordings():
    assert av.windows(np.ones(4000, np.float32)).shape == (1, 10000)
    assert av.windows(np.ones(27000, np.float32)).shape == (2, 10000)
    assert np.isfinite(av.simple(np.random.default_rng(0).normal(size=20000))).all()


def test_the_valve_evaluation_finds_a_real_signal_and_not_a_confound(tmp_path):
    """The label is in the "heart" features everywhere; the "simple" ones only tell the ill of BMD-HS by the recording."""
    rng, rows, heart, simple = np.random.default_rng(0), [], [], []
    for part in "abc":
        for i in range(60):
            rows.append(dict(rec_id=f"{part}{i}", set="physionet2016", part=part, patient=f"{part}{i}", group=f"{part}{i}", abnormal=i % 2,
                             AS=-1, AR=-1, MR=-1, MS=-1))
    for i in range(60):
        for k in range(2):
            ill = int(i % 3 > 0)
            rows.append(dict(rec_id=f"m{i}_{k}", set="bmdhs", part="bmdhs", patient=f"m{i}", group=f"m{i}", abnormal=ill,
                             AS=ill * (i % 2), AR=ill * (1 - i % 2), MR=ill * (i % 2), MS=ill * (1 - i % 2)))
    for r in rows:
        heart.append(rng.normal(0, 1, 6) + 2.5 * r["abnormal"])
        simple.append(rng.normal(0, 1, 6) + (2.5 * r["abnormal"] if r["set"] == "bmdhs" else 0))
    pd.DataFrame(rows).to_csv(tmp_path / "recordings.csv", index=False)
    np.save(tmp_path / "features_heart.npy", np.array(heart, np.float32))
    np.save(tmp_path / "features_simple.npy", np.array(simple, np.float32))
    av.evaluate(argparse.Namespace(out=tmp_path, bootstrap=30, repeats=1))
    d = __import__("json").loads((tmp_path / "valve_report.json").read_text())["decision"]
    assert d["offered_in_the_product"] and d["mean_over_databases"]["heart"] > 0.9 and d["mean_over_databases"]["simple"] < 0.7


def test_the_unseen_sets_are_read_by_people_and_echo(tmp_path):
    """Jordan: "N" is a point without regurgitation, not a healthy person; the truth is the largest echo grade of the person."""
    import soundfile as sf
    x = np.zeros(4000, np.float32)
    rows = [[1, 40, "F", "A", "N", None, "N", None, None], [None, None, None, "M", "N", None, "MR", 2, None],
            [2, 60, "M", "A", "N", None, "N", None, None], [None, None, None, "T", "TR", None, "tr ", 0, None],
            [3, 70, "M", "A", "ME", None, "ME", None, None], [4, 50, "F", "A", "N", None, "N", None, None]]
    (tmp_path / "j/N").mkdir(parents=True)
    (tmp_path / "j/MR").mkdir()
    pd.DataFrame(rows, columns=[f"c{i}" for i in range(9)]).to_excel(tmp_path / "j/a.xlsx", index=False)
    for f in ("N/E_H_1_A.wav", "MR/E_H_1_M.wav", "N/E_H_2_A.wav", "N/E_H_3_A.wav"):      # person 4 has no recording
        sf.write(tmp_path / "j" / f, x, 4000)
    rec, who = av.jordan(tmp_path / "j")
    who = who.set_index("patient")
    assert who.ill.to_dict() == {"jordan/1": 1, "jordan/2": 0, "jordan/3": 0} and who.heard.to_dict() == {"jordan/1": 0, "jordan/2": 1, "jordan/3": 1}
    assert who.lesions["jordan/2"] == "TR" and who.prosthesis["jordan/3"] == 1 and who.age["jordan/1"] == 40
    assert set(rec.patient) == set(who.index)
    (tmp_path / "y").mkdir()
    sf.write(tmp_path / "y/RT050R3S100D065B076.wav", x, 4000)
    r = av.young(tmp_path / "y").iloc[0]
    assert (r.patient, r.rest, r.systolic, r.diastolic, r.b) == ("young/050", 1, 100, 65, 76)


def test_the_alarm_threshold_comes_from_other_databases():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    t = pd.DataFrame({"part": np.repeat(list("abcd"), 100), "abnormal": np.tile([0, 1], 200)})
    x = rng.normal(0, 1, (400, 3)) + 2 * t.abnormal.to_numpy()[:, None]
    thr = av.lodo_threshold(LogisticRegression(), x, t)
    z = LogisticRegression().fit(x, t.abnormal).decision_function(x)
    assert 0.85 < np.mean(z[t.abnormal == 0] < thr) < 0.95
