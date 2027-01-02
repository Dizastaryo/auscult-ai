"""The program that decides whether the middle network replaces the served one."""
import numpy as np
import pandas as pd
import pytest

from cardio.mid_verdict import pair_verdict, verdict


def _tables(gap: float, hurt: float = 0.0, n: int = 1000, seed: int = 0):
    """Scores of ill and healthy children `gap` apart; on a foreign stethoscope everything moves up by `hurt`."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    t = pd.DataFrame({"patient": [f"p{i:04d}" for i in range(n)], "group": [f"g{i // 2}" for i in range(n)], "dataset": np.where(np.arange(n) % 4 < 2, "circor", "zchsound"),
                      "fold": [str(i // 2 % 5) for i in range(n)], "y": y, "score": gap * y + rng.standard_normal(n)})
    noise = pd.concat([t.assign(noise=s) for s in ("clean", "10dB", "5dB", "0dB")])
    device = pd.concat([t.assign(device="own", equalized=False), t.assign(device="foreign", equalized=False, score=t.score + hurt)])
    return noise, device


def test_a_better_network_replaces_the_served_one_only_when_everything_holds():
    old, _ = _tables(2.5)
    noise, device = _tables(4.5, seed=1)
    r = verdict(noise, device, old, (5.0, 9.0), n=300)
    assert r["checks"]["1 AUROC not lower by more than 0.01 on each set"] and r["unclear"]["ci95"][1] < 0
    assert r["checks"]["5 foreign stethoscope: better than the served network on both"]
    assert verdict(noise, device, old, (5.0, 11.0), n=50)["replaces"] is False                 # too slow
    assert verdict(noise, device, old, None, n=50)["checks"]["4 at most twice the time"] is None
    noise, device = _tables(4.5, hurt=3.0, seed=1)
    assert verdict(noise, device, old, (5.0, 9.0), n=50)["replaces"] is False                  # a foreign stethoscope raises false alarms


def test_the_same_network_does_not_replace_itself_and_other_children_are_refused():
    old, device = _tables(2.5)
    r = verdict(old, device, old, (5.0, 5.0), n=50)
    assert r["unclear"]["difference"] == 0 and r["replaces"] is False
    with pytest.raises(AssertionError, match="other children"):
        verdict(old[old.fold != "4"], device, old, n=10)


def test_the_pair_is_judged_on_the_fresh_folds_only():
    old, old_device = _tables(2.5)
    noise, device = _tables(3.0, seed=1)
    r = pair_verdict(noise, device, old, old_device, (5.0, 8.0), n=200)
    assert r["fresh_children"] == 400 and r["unclear_under_noise_change"]["ci95"][1] < 0                # two independent ears hear more
    assert r["checks"]["1 fresh: AUROC not lower by more than 0.01"] and r["checks"]["6 at most twice the time"]
    spoilt = noise.assign(score=noise.score.where(~noise.fold.isin(["0", "1", "2"]), -noise.score))      # the old folds may say anything about AUROC
    assert pair_verdict(spoilt, device, old, old_device, n=20)["auroc_fresh"] == r["auroc_fresh"]
    with pytest.raises(AssertionError, match="different children"):
        pair_verdict(noise[noise.fold != "4"], device, old, old_device, n=10)
