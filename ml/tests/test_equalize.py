"""cardio.equalize: an unfamiliar stethoscope is moved to a familiar spectrum, and what happens inside a beat stays."""
import numpy as np

from cardio import equalize as eq
from cardio.config import SAMPLE_RATE


def _sound(tilt: float, seed: int, n: int = 20000) -> np.ndarray:
    x = np.random.default_rng(seed).normal(0, 1, n)
    return eq.shape(x, tilt * np.arange(8.0))


def test_the_spectrum_moves_to_the_closest_training_set(tmp_path):
    e = eq.Equalizer.fit({"dark": np.stack([eq.bands_db(_sound(-5 + 0.1 * (i % 5), i)) for i in range(40)]),
                          "bright": np.stack([eq.bands_db(_sound(0.1 * (i % 5), i)) for i in range(40)])})
    x = eq.shape(_sound(-5, 99), np.array([0, 0, 0, 12, 12, 0, 0, 0.0]))                       # a dark one with 120-260 Hz lifted
    assert e.distance(eq.bands_db(x)).min() > 1                                               # nobody in the training sounds like that
    y = e(x)
    dark = e.mean[e.names.index("dark")]
    assert np.abs(eq.bands_db(y) - dark).max() < 2.5 < np.abs(eq.bands_db(x) - dark).max()
    e.save(tmp_path / "e.json")
    assert np.allclose(eq.Equalizer.load(tmp_path / "e.json")(x), y)


def test_the_rhythm_inside_the_recording_stays():
    """The filter is one for the whole recording: a burst in systole is still louder than diastole by as much as before."""
    t = np.arange(20000) / SAMPLE_RATE
    burst = np.sin(2 * np.pi * 150 * t) * (t % 1 < 0.3)
    y = eq.shape(burst, np.linspace(-10, 10, 8))
    level = lambda v, sel: 20 * np.log10(np.sqrt(np.mean(v[sel] ** 2)) + 1e-12)
    inside, outside = (t % 1 > 0.05) & (t % 1 < 0.25), (t % 1 > 0.45) & (t % 1 < 0.85)
    assert level(y, inside) - level(y, outside) > 40


def test_a_made_up_stethoscope_is_the_same_for_one_person():
    x, z = _sound(0, 1), _sound(0, 2)
    gain = lambda a, b: eq.bands_db(b) - eq.bands_db(a)
    assert np.abs(gain(x, eq.foreign(x, "p1")) - gain(z, eq.foreign(z, "p1"))).max() < 1.0
    assert np.abs(gain(x, eq.foreign(x, "p1")) - gain(x, eq.foreign(x, "p2"))).max() > 5.0


def _answers(shift_own: float, shift_foreign: float):
    """Made-up children: equalizing changes nothing on the own stethoscope; a foreign one adds `shift` to every score."""
    import pandas as pd
    rng, rows = np.random.default_rng(0), []
    for i in range(1000):
        ill, base = i % 3 == 0, rng.normal(0, 1)
        for device, equal, shift in (("own", False, 0), ("own", True, shift_own), ("foreign", False, 5), ("foreign", True, shift_foreign)):
            rows.append(dict(patient=f"p{i}", fold=str(i % 5), dataset="circor" if i % 2 else "zchsound", pathology=int(ill), patient_murmur=int(ill), weight=1.0,
                             logit=base + 6 * ill + shift, device=device, equalized=equal))
    return pd.DataFrame(rows)


def test_the_rule_decides():
    good = eq.verdict(_answers(0.0, 0.1), n=200)
    assert good["switched_on"] and good["answers"]["foreign, as it is"]["false_alarm"] > 0.2 > good["answers"]["foreign, equalized"]["false_alarm"]
    bad = eq.verdict(_answers(0.0, -4.0), n=200)                                             # it hides the murmur together with the device
    assert not bad["switched_on"] and not bad["checks"]["foreign: missed at most 5%"] and bad["checks"]["foreign: fewer false alarms"]
