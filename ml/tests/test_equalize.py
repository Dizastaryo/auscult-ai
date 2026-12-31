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
