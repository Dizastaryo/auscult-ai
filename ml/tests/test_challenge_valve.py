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
