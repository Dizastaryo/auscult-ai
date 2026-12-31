"""CPU kernels with the large teacher's answers for cardio.distill_cached: python tools/kaggle_mid.py -> runs/kaggle/answers-{a,b}.
Two kernels, one after the other: the account's five CPU places are shared with other work, this takes one of them. The training itself
runs on GitHub's machines (.github/workflows/mid.yml) and needs only these answers."""
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / "tools/kaggle_valve.py"))
BODY = '''DATA = W / "data"
run("-m", "cardio.download", "--root", DATA, "--set", "children")
run("-m", "cardio.manifest", "--root", DATA, "--cache")
import hashlib, pandas as pd
m = pd.read_csv(DATA / "manifest.csv", dtype={"fold": str}, keep_default_na=False)
test = sorted(m[m.fold == "test"].patient.unique())
assert hashlib.sha1(",".join(test).encode()).hexdigest() == "8a036a61985666098835383722197af67a0461d6", "locked test changed"
found = sorted(pathlib.Path("/kaggle/input").rglob("heart_zoom/fold0/model.pt"))
assert found, "no teacher in the input"
common = ["-m", "cardio.distill_cached", "answers", "--root", DATA, "--teacher", found[0].parents[1]]
run(*common, "--out", W / "trial", "--cache", W / "trial_cache", "--people", 1, "--repeats", 1, "--folds", 0)      # fails early, if at all
OUT = pathlib.Path("/kaggle/working/answers")
for k in FOLDS:
    run(*common, "--out", OUT, "--cache", W / "cache", "--repeats", 8, "--folds", k)
'''
for name, folds in (("a", (0, 1, 2)), ("b", (3, 4))):
    d = ROOT / "runs/kaggle" / f"answers-{name}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(V["HEAD"] + BODY.replace("FOLDS", repr(folds)), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{V['USER']}/tynda-answers-{name}", "title": f"tynda-answers-{name}", "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [V["FOUNDATION"]]}, indent=1))
print("runs/kaggle/answers-a, answers-b")
