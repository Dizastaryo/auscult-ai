"""CPU kernels for cardio.distill_cached, one per fold: python tools/kaggle_mid.py -> runs/kaggle/mid-<fold>, pushed with tools/kg.sh."""
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / "tools/kaggle_valve.py"))
BODY = '''FOLD = "K"
DATA = W / "data"
for s in ("children", "noise"):
    run("-m", "cardio.download", "--root", DATA, "--set", s)
run("-m", "cardio.manifest", "--root", DATA, "--cache")
import hashlib, pandas as pd
m = pd.read_csv(DATA / "manifest.csv", dtype={"fold": str}, keep_default_na=False)
test = sorted(m[m.fold == "test"].patient.unique())
assert hashlib.sha1(",".join(test).encode()).hexdigest() == "8a036a61985666098835383722197af67a0461d6", "locked test changed"
found = sorted(pathlib.Path("/kaggle/input").rglob("heart_zoom/fold0/model.pt"))
assert found, "no teacher in the input"
common = ["-m", "cardio.distill_cached", "--root", DATA, "--teacher", found[0].parents[1], "--noise", DATA, "--folds", FOLD]
run(*common, "--out", W / "trial", "--cache", W / "trial_cache", "--people", 1, "--repeats", 1, "--bags", 24, "--epochs", 1)     # fails early, if at all
OUT = pathlib.Path("/kaggle/working/mid")
run(*common, "--out", OUT, "--cache", W / "cache", "--hours", HOURS)
run("-m", "cardio.noise_eval", "--root", DATA, "--noise", DATA, "--runs", f"mid={OUT}", "--out", OUT / f"noise{FOLD}", "--bootstrap", 100)
'''
for k in range(5):
    d = ROOT / "runs/kaggle" / f"mid-{k}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(V["HEAD"] + BODY.replace('"K"', f'"{k}"').replace("HOURS", "10.3"), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{V['USER']}/tynda-mid-{k}", "title": f"tynda-mid-{k}", "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [V["FOUNDATION"]]}, indent=1))
print("runs/kaggle/mid-0..4", round((d / "run.py").stat().st_size / 1e3), "KB")
