"""CPU kernel: the second valve test (ml/docs/adult_valve.md) and the served models on the new sets.  python tools/kaggle_external.py"""
import io
import json
import runpy
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = "--skip-served" in sys.argv                     # the served models' part is done already
V = runpy.run_path(str(ROOT / "tools/kaggle_valve.py"))
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((ROOT / "server/heartapi").glob("*.py")):
        z.write(f, f"heartapi/{f.name}")
    for f in sorted(p for d in ("children", "adults") for p in (ROOT / "models" / d).rglob("*") if p.is_file()):
        z.write(f, f.relative_to(ROOT).as_posix())
DS = ROOT / "runs/kaggle/served-dataset"            # a private dataset: a kernel's source may not be this large
DS.mkdir(parents=True, exist_ok=True)
(DS / "served.bin").write_bytes(buf.getvalue())       # a zip under another name, so Kaggle leaves it whole
(DS / "dataset-metadata.json").write_text(json.dumps({"title": "tynda-served", "id": f"{V['USER']}/tynda-served", "licenses": [{"name": "other"}]}))
BODY = f'''SKIP_SERVED = {SKIP}
zipfile.ZipFile(next(pathlib.Path("/kaggle/input").rglob("served.bin"))).extractall(W)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "av", "openpyxl", "fastapi", "sqlalchemy", "python-multipart", "httpx", "anthropic"], check=True)
import hashlib, urllib.request
N = W / "new"; N.mkdir()
def fetch(key, sha, name):
    q = urllib.request.Request(f"https://data.mendeley.com/public-api/zip/{{key}}/download/1", headers={{"User-Agent": "Mozilla/5.0"}})
    b = urllib.request.urlopen(q, timeout=300).read()
    assert hashlib.sha256(b).hexdigest() == sha, name + " changed on the server"
    zipfile.ZipFile(io.BytesIO(b)).extractall(N / name)
fetch("jfbdvjw6sf", "272d841cab644939e905ba531582f31159fb55d3199b99f4156c1d1591040dfd", "jordan")
fetch("5447z7m2rr", "b36f8b40df8b13dd442b201dcdd071f8dba95b36b953cd32cbd926a61d7768a2", "kids")
fetch("fwx556cgjy", "acdaa9d7c1a376b40cba94c6f9f1bf8dde8476fc45e1b1b6b637b6c27b76726c", "young")
for z in (N / "young").rglob("*.zip"): zipfile.ZipFile(z).extractall(N / "young")
from cardio import download as d
d._archive(d.M2D_ZIP, W / "data", "m2d")
I = pathlib.Path("/kaggle/input")
heart = [p for p in I.rglob("encoder.pth") if p.parent.name == "heart"][0]
train = [p for p in I.rglob("features_simple.npy") if (p.parent / "features_heart.npy").exists() and (p.parent / "features_audioset.npy").exists()][0].parent
OUT = pathlib.Path("/kaggle/working/external"); OUT.mkdir(exist_ok=True)
(W / "served.py").write_text(\'\'\'SERVED_CODE\'\'\')
one = None if SKIP_SERVED else subprocess.Popen([sys.executable, str(W / "served.py"), str(N), str(OUT)], env={{**os.environ, "OMP_NUM_THREADS": "1", "HEARTAPI_OPTIMIZE": "0", "PYTHONPATH": str(W)}})
run("-m", "cardio.adult_valve", "external", "--jordan", N / "jordan", "--young", N / "young", "--train", train, "--out", OUT,
    "--encoders", f"heart={{heart}}", f"audioset={{W}}/data/m2d")
assert one is None or one.wait() == 0, "the served models' part failed"
'''
SERVED_CODE = '''
import sys, pandas as pd
from pathlib import Path
from cardio.adult_valve import jordan, young
from heartapi.audio import decode
from heartapi.engine import Engine
N, OUT = Path(sys.argv[1]), Path(sys.argv[2])
e = Engine.load(Path("models"))
rec, who = jordan(N / "jordan"); y = young(N / "young")
def read(paths):
    out, bad = {}, []
    for i, p in enumerate(paths):
        try:
            d = decode(Path(p).read_bytes()); bad += [q.value for q in d.quality if q.value != "ok"]
            if d.usable: out[f"r{i}"] = d.signal
        except Exception as x: bad.append(type(x).__name__)
    return out, bad
rows = []
jobs = [("jordan", p, g.path.tolist(), {}) for p, g in rec.groupby("patient")]
jobs += [("young_first", p, g.sort_values("session").path.tolist()[:1], {"b": int(g.sort_values("session").b.iloc[0])}) for p, g in y[y.rest == 1].groupby("patient")]
jobs += [("young_rest5", p, g.path.tolist(), {"b": float(g.b.median())}) for p, g in y[y.rest == 1].groupby("patient")]
jobs += [("young_exercise", p, g.path.tolist(), {"b": float(g.b.median())}) for p, g in y[y.rest == 0].groupby("patient")]
for k, (part, person, paths, extra) in enumerate(jobs):
    s, bad = read(paths); r = {"set": part, "person": person, "files": len(paths), "usable": len(s), "quality": "+".join(sorted(set(bad))), **extra}
    if s:
        a = e.adult(s); r |= {"pump": a.pump.verdict.value, "pump_score": a.pump.score, "ef": a.pump.ef_estimate, "rhythm": a.rhythm.verdict, "bpm": a.pulse.bpm}
    rows.append(r)
    if k % 25 == 0: print("served", k, len(jobs), flush=True)
pd.DataFrame(rows).to_csv(OUT / "served_adults.csv", index=False)
rows = []
for w in sorted((N / "kids").rglob("*.wav")):
    s, bad = read([w]); r = {"file": w.stem, "abnormal": int("abnormal" in w.parent.name.lower()), "quality": "+".join(sorted(set(bad))), "usable": len(s)}
    if s:
        c, _ = e.child(s); r |= {"verdict": c.verdict.value, "score": c.score}
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "served_kids_bd.csv", index=False)
print("served: done", flush=True)
'''
d = ROOT / "runs/kaggle/valve-external"
d.mkdir(parents=True, exist_ok=True)
(d / "run.py").write_text(V["HEAD"] + BODY.replace("SERVED_CODE", SERVED_CODE), encoding="utf-8")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{V['USER']}/tynda-valve-external", "title": "tynda-valve-external", "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [f"{V['USER']}/tynda-served"], "competition_sources": [],
    "kernel_sources": [V["FOUNDATION"], f"{V['USER']}/tynda-valve-eval"]}, indent=1))
print(d, round((d / "run.py").stat().st_size / 1e6, 1), "MB")
