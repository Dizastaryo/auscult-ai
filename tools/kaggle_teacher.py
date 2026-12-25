"""CPU kernel: can the large children's model (heart_zoom) serve? Its speed on a CPU (float32 and int8) and its answers under held-out noise.
python tools/kaggle_teacher.py -> runs/kaggle/teacher-noise, pushed with tools/kg.sh."""
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(str(ROOT / "tools/kaggle_valve.py"))
KIDS = (ROOT / "runs/quality_kids.csv").read_text()           # the 250 development children of the recording quality study
BODY = f'''KIDS = {KIDS!r}
DATA = W / "data"
from cardio import download as d
d._archive(d.CIRCOR_ZIP, DATA, "circor"); d._archive(d.ZCH_ZIP, DATA, "zchsound", d.ZCH_SHA256)
d._archive(d.ESC50_ZIP, DATA, "esc50"); d._archive(d.FSDD_ZIP, DATA, "fsdd")
run("-m", "cardio.manifest", "--root", DATA, "--cache")
found = sorted(pathlib.Path("/kaggle/input").rglob("heart_zoom/fold0/model.pt"))
assert found, "no teacher in the input"
T = found[0].parents[1]
import json, time, numpy as np, torch
from cardio.model import HeartNet
from cardio.train import load_signals, read_manifest
from cardio import dsp
OUT = pathlib.Path("/kaggle/working/teacher"); OUT.mkdir(exist_ok=True)
net = HeartNet(json.loads((T / "fold0/done.json").read_text())["backbone"])
net.load_state_dict({{k: v.float() if v.is_floating_point() else v for k, v in torch.load(T / "fold0/model.pt", map_location="cpu", weights_only=True).items()}})
net.frontend.fast = True; net.eval()
small = torch.ao.quantization.quantize_dynamic(net, {{torch.nn.Linear}}, dtype=torch.qint8)
m = read_manifest(DATA); m = m[m.fold == "0"].iloc[::12]
sig = load_signals(m, DATA)
x = torch.from_numpy(np.concatenate([dsp.windows(sig[r]) for r in m.rec_id])[:192])
res = {{"threads": torch.get_num_threads(), "windows": len(x)}}
with torch.no_grad():
    for name, n in (("float32", net), ("int8", small)):
        n(x[:16]); t0 = time.time(); z = torch.cat([n(x[i:i + 16])[0].float() for i in range(0, len(x), 16)])
        res[name + "_s_per_window"] = (time.time() - t0) / len(x); res[name] = z
a, b = res.pop("float32").numpy(), res.pop("int8").numpy()
res["int8_vs_float32"] = {{"corr": float(np.corrcoef(a, b)[0, 1]), "mean_abs_diff": float(np.abs(a - b).mean()), "logit_sd": float(a.std())}}
print(json.dumps(res, indent=1), flush=True); (OUT / "speed.json").write_text(json.dumps(res, indent=1))
(W / "kids.csv").write_text(KIDS)
run("-m", "cardio.noise_eval", "--root", DATA, "--noise", DATA, "--runs", f"teacher={{T}}", "--patients", W / "kids.csv", "--out", OUT, "--bootstrap", 200)
'''
d = ROOT / "runs/kaggle/teacher-noise"
d.mkdir(parents=True, exist_ok=True)
(d / "run.py").write_text(V["HEAD"] + BODY, encoding="utf-8")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{V['USER']}/tynda-teacher-noise", "title": "tynda-teacher-noise", "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
    "kernel_sources": [V["FOUNDATION"]]}, indent=1))
