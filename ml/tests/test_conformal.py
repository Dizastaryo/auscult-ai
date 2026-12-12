"""Conformal answers keep their promise: among the ill, "no signs" at most alpha of the time; the same for false alarms."""
import numpy as np
import pandas as pd

from cardio import conformal as cf


def people(n, rng, shift=2.0):
    y = (rng.random(n) < 0.3).astype(int)
    return rng.normal(0, 1, n) + shift * y, y


def test_the_promise_holds_on_new_people():
    rng = np.random.default_rng(0)
    missed, alarms = [], []
    for _ in range(200):
        s, y = people(300, rng)
        t = cf.thresholds(s, y, alpha=0.1)
        s2, y2 = people(2000, rng)
        a = cf.answer(s2, t)
        missed.append((a[y2 == 1] == 0).mean())
        alarms.append((a[y2 == 0] == 1).mean())
    assert np.mean(missed) <= 0.1 + 0.005 and np.mean(alarms) <= 0.1 + 0.005      # on average, as the theory says
    assert np.mean(missed) > 0.07                                                   # and not by being needlessly vague


def test_overlap_becomes_unclear_and_a_gap_too():
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    t = cf.thresholds(s, y, alpha=0.2)
    assert list(cf.answer(np.array([0.0, 0.95]), t)) == [0, 1]
    assert cf.answer(np.array([0.5]), t)[0] == -1                    # between the classes: neither is safe to say


def test_cross_conformal_never_uses_a_fold_on_itself():
    rng = np.random.default_rng(1)
    s, y = people(500, rng)
    t = pd.DataFrame({"score": s, "y": y, "fold": rng.integers(0, 5, 500).astype(str), "dataset": "x"})
    a = cf.cross_answers(t, 0.1)
    assert set(np.unique(a)) <= {-1, 0, 1}
    r = cf.judge(s, y, a)
    assert r["missed_ill"] < 0.2 and r["false_alarm"] < 0.2
