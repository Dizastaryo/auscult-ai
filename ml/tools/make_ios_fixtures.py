"""Reference vectors for the Swift port of dsp.condition: python ml/tools/make_ios_fixtures.py"""
import json
from pathlib import Path

import numpy as np

from cardio import config, dsp

OUT = Path(__file__).resolve().parents[2] / "ios/CardioCore/Tests/CardioCoreTests/Fixtures/dsp.json"


def main() -> None:
    rng = np.random.default_rng(7)
    cases = []
    for sr in (48000, 44100, 4000, 2000):
        x = np.round(0.2 * rng.standard_normal(int(sr * 0.15)), 5)
        y = dsp.condition(x, sr)
        cases.append({"sampleRate": sr, "input": x.tolist(), "output": [round(float(v), 8) for v in y]})
    starts = [{"length": n, "count": len(dsp.windows(np.zeros(n)))} for n in (100, config.WINDOW, config.WINDOW + 1, 3 * config.WINDOW + 7, 40000)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"sos": dsp.SOS.tolist(), "window": config.WINDOW, "hop": config.HOP, "cases": cases, "windows": starts}))
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
