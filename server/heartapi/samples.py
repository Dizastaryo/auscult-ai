"""Example recordings for trying the app without a stethoscope: a page to open in Safari on the phone, files to save to "Files".

They come from open research datasets and live outside the repository (SAMPLES_DIR, default <MODELS_DIR>/samples) with an index.json:
    {"source": "...", "sets": [{"title": "...", "note": "...", "files": ["a.wav", ...]}]}
Without the folder the page does not exist.
"""
import html
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse

from .analysis import Refusal


def load(folder: Path) -> dict | None:
    index = folder / "index.json"
    if not index.is_file():
        return None
    data = json.loads(index.read_text(encoding="utf-8"))
    for s in data.get("sets", []):
        s["files"] = [f for f in s.get("files", []) if (folder / f).is_file() and "/" not in f and "\\" not in f]
    return data


def page(data: dict) -> str:
    e = html.escape
    sets = []
    for s in data["sets"]:
        files = "".join(f'<a class="f" href="/samples/{e(f)}" download>{e(f)}</a>' for f in s["files"])
        sets.append(f'<section><h2>{e(s["title"])}</h2><p>{e(s.get("note", ""))}</p>{files}</section>')
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tyńda · примеры записей</title><style>
body{{font:16px/1.45 -apple-system,system-ui,sans-serif;background:#F4F6F9;color:#0F1B2A;margin:0;padding:24px 20px 48px;max-width:640px}}
h1{{font:italic 500 30px Georgia,serif;margin:0 0 8px}} h2{{font-size:17px;margin:0 0 4px}} p{{color:#0f1b2ab0;margin:0 0 12px}}
section{{background:#FFFFFF;border-radius:20px;padding:16px;margin-top:16px;box-shadow:0 6px 12px #0f2a4a14}}
.f{{display:block;padding:12px 14px;margin-top:8px;border-radius:14px;background:#E8EDF3;color:#1D5FC2;text-decoration:none;font:14px ui-monospace,monospace}}
small{{display:block;margin-top:24px;color:#0f1b2a8a}}</style></head><body>
<h1>Примеры записей</h1><p>Нажмите на файл и сохраните его в «Файлы». Потом в Tyńda прикрепите его к нужной точке: номер точки есть в имени файла
(AV — аортальная, PV — лёгочная, TV — трикуспидальная, MV — митральная).</p>{''.join(sets)}
<small>{e(data.get("source", ""))}</small></body></html>"""


def mount(app: FastAPI, folder: Path) -> None:
    @app.get("/samples", include_in_schema=False)
    def samples_page():
        data = load(folder)
        if data is None:
            raise Refusal(404, "not_found", "Примеров на этом сервере нет.")
        return HTMLResponse(page(data))

    @app.get("/samples/{name}", include_in_schema=False)
    def sample_file(name: str):
        data = load(folder)
        if data is None or not any(name in s["files"] for s in data["sets"]):
            raise Refusal(404, "not_found", "Такого файла нет.")
        return FileResponse(folder / name, media_type="audio/wav" if name.endswith(".wav") else "audio/flac", filename=name)
