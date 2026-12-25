"""CPU kernels for cardio.adult_valve: python tools/kaggle_valve.py  ->  runs/kaggle/valve-{heart,audioset,eval}/ , pushed with tools/kg.sh."""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines() if l.startswith("KAGGLE_USERNAME="))
FOUNDATION = f"{USER}/notebook5706b6e3b8"          # the run that trained the heart encoder

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted([*(ROOT / "ml/cardio").glob("*.py"), *(ROOT / "ml/cardio/splits").glob("*.csv")]):
        z.write(f, f.relative_to(ROOT / "ml").as_posix())
CODE = base64.b64encode(buf.getvalue()).decode()

HEAD = f'''import base64, io, os, pathlib, subprocess, sys, zipfile
CODE = "{CODE}"
W = pathlib.Path("/kaggle/temp/work"); W.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(W); os.chdir(W); sys.path.insert(0, str(W))
OUT = pathlib.Path("/kaggle/working/valve"); OUT.mkdir(parents=True, exist_ok=True)
def run(*cmd):
    print(">>>", *cmd, flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "soundfile", "timm"], check=True)
'''
EXTRACT = '''DATA = W / "data"
from cardio import download as d
d._archive(d.M2D_ZIP, DATA, "m2d")
d._archive(d.BMDHS_ZIP, DATA, "bmdhs")
d._archive(f"{d.PHYSIONET_2016}/training.zip", DATA, "physionet2016")
heart = sorted(p for p in pathlib.Path("/kaggle/input").rglob("encoder.pth") if p.parent.name == "heart")
assert heart, "no heart encoder in the input"
enc = ["--encoders", f"heart={heart[0]}", f"audioset={DATA}/m2d"]
run("-m", "cardio.adult_valve", "extract", "--root", DATA, "--out", W / "trial", *enc, "--only", "NAME", "--limit", 4)   # fails early, if at all
run("-m", "cardio.adult_valve", "extract", "--root", DATA, "--out", OUT, *enc, "--only", "NAME")
'''
EVAL = '''import shutil
for f in pathlib.Path("/kaggle/input").rglob("valve/*"):
    if f.name == "recordings.csv" or f.name.startswith("features_"):
        shutil.copy(f, OUT / f.name)
print(sorted(p.name for p in OUT.iterdir()))
run("-m", "cardio.adult_valve", "evaluate", "--out", OUT)
'''
for name, body, sources in (("heart", EXTRACT.replace("NAME", "heart"), [FOUNDATION]), ("audioset", EXTRACT.replace("NAME", "audioset"), [FOUNDATION]),
                            ("eval", EVAL, [f"{USER}/tynda-valve-heart", f"{USER}/tynda-valve-audioset"])):
    d = ROOT / "runs/kaggle" / f"valve-{name}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(HEAD + body, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/tynda-valve-{name}", "title": f"tynda-valve-{name}", "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": sources}, indent=1))
    print(d)
