"""Real answers of the server, saved as the iOS app's test fixtures (ios/AuscultKit/Tests/AuscultKitTests/Fixtures).
The Swift tests decode them, so a change of the contract on either side fails a test.  Run: python server/tools/contract_fixtures.py"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["AUSCULT_NO_ENV_FILE"] = "1"
os.environ.pop("ANTHROPIC_API_KEY", None)
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]

import httpx  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from cardio.model import AdultNet, HeartNet  # noqa: E402
from heartapi.app import create_app  # noqa: E402
from heartapi.settings import Settings  # noqa: E402
from test_api import heart, save_folds, wav  # noqa: E402
from test_app import SECRET, FakeBridge, FakeClaude, born, call, text  # noqa: E402

OUT = HERE.parent / "ios" / "AuscultKit" / "Tests" / "AuscultKitTests" / "Fixtures"


def models(root: Path) -> Path:
    run = root / "children" / "demo"
    save_folds(run, HeartNet)
    (run / "metrics.json").write_text(json.dumps({"calibration": {"a": 1.0, "b": 0.0, "main": 0.45, "low": 0.45, "high": 0.45},
                                                  "oof": {"datasets": {"zchsound": {"auroc": {"value": 0.98}}}}}))
    (run / "types.json").write_text(json.dumps({"named_defects": ["VSD", "ASD"]}))
    (root / "adults" / "rhythm").mkdir(parents=True)
    (root / "adults" / "rhythm" / "rhythm_model.json").write_text((HERE.parent / "runs" / "adults" / "rhythm" / "rhythm_model.json").read_text())
    pump = root / "adults" / "pump" / "demo"
    save_folds(pump, AdultNet)
    (pump / "metrics.json").write_text(json.dumps({"head": {"mean": [0, 0], "scale": [1, 1], "coef": [1.0, -1.0], "intercept": 0.0, "main": 0.5,
                                                            "low": 0.3, "high": 0.7},
                                                   "scales": {k: {"logit_40": [0, 1], "ef_pred": [0.58, 0.1]} for k in ("0", "1")}, "oof": {"auroc": {"value": 0.9}}}))
    heard = root / "auscultation" / "segnet" / "fold0"          # the real segmentation network: the beat's picture in the fixtures is a real one
    heard.mkdir(parents=True)
    shutil.copy(HERE.parent / "models" / "auscultation" / "segnet" / "fold0" / "model.pt", heard / "model.pt")
    return root


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    claude, bridge = FakeClaude(), FakeBridge()
    cfg = Settings.from_env(models_dir=models(tmp / "models"), data_dir=tmp, database_url=f"sqlite:///{(tmp / 'a.db').as_posix()}", api_key=None,
                            bridge_url="http://bridge", bridge_secret=SECRET, wa_number="77000000001", admin_login=None, admin_password=None,
                            demo_code="2468")
    saved = {}

    def keep(name, r):
        assert r.status_code < 300 or name.startswith("error"), (name, r.status_code, r.text)
        saved[name] = r.json()
        return r.json()

    with TestClient(create_app(settings=cfg, claude=claude, bridge_transport=httpx.MockTransport(bridge.handler), panel=tmp)) as c:
        s = keep("login_started", c.post("/v1/auth/whatsapp"))
        keep("login_pending", c.get(f"/v1/auth/whatsapp/{s['id']}", headers={"x-login-secret": s["secret"]}))
        c.post("/internal/whatsapp/incoming", json={"phone": "+77011232145", "code": s["code"]}, headers={"x-bridge-secret": SECRET})
        polled = keep("login_verified", c.get(f"/v1/auth/whatsapp/{s['id']}", headers={"x-login-secret": s["secret"]}))
        h = {"Authorization": f"Bearer {polled['token']}"}
        c.patch("/v1/me", json={"name": "Айгерим"}, headers=h)
        me = c.post("/v1/people", json={"name": "Айгерим", "relation": "self", **born(34)}, headers=h).json()
        alia = keep("person", c.post("/v1/people", json={"name": "Алия", "relation": "child", **born(6)}, headers=h))
        keep("me", c.get("/v1/me", headers=h))
        chat = keep("chat_new", c.post("/v1/chats", headers=h))
        claude.script = [call("list_people", {}), call("show_choices", {"options": ["Быстро устаёт", "Ничего из этого"], "multiple": True},
                                                       say="Алии 6 лет, поэтому послушает детская модель. Замечали что-то из этого?"), text("")]
        keep("say_choices", c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Хочу проверить Алию"}, headers=h))
        claude.script = [call("report_symptoms", {"symptoms": ["fatigue"], "risk_factors": ["prematurity"],
                                                  "summary": "Быстро устаёт на прогулках два месяца. Родилась на 35-й неделе."}),
                         call("request_recordings", {"person_id": alia["id"], "symptoms": ["fatigue"]}), text("Прикрепите записи.")]
        keep("say_request", c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Быстро устаёт"}, headers=h))
        claude.script = [call("give_plan", {"person_id": alia["id"], "urgency": "weeks", "specialist": "pediatric_cardiologist",
                                            "tests": [{"code": "echo", "why": "увидеть строение сердца и клапаны"}],
                                            "summary": "Шум и быстрая утомляемость вместе стоит показать детскому кардиологу."},
                              say="Модель услышала шум, который стоит показать детскому кардиологу."), text("")]
        files = [("files", (f"r{i}.wav", wav(heart(murmur=i == 0, seed=i)), "audio/wav")) for i in range(2)]
        rec = keep("recordings", c.post(f"/v1/chats/{chat['id']}/recordings", data={"sites": "PV,MV"}, files=files, headers=h))
        rid = next(m for m in rec["messages"] if m["kind"] == "analysis")["data"]["result_id"]
        keep("result_child", c.get(f"/v1/results/{rid}", headers=h))
        keep("chat", c.get(f"/v1/chats/{chat['id']}", headers=h))
        keep("chats", c.get("/v1/chats", headers=h))

        paper = c.post("/v1/chats", headers=h).json()          # the paperclip: checked at once, "Чьи это записи?", the verdict first
        files = [("files", ("AUD-20261212-WA0011.wav", wav(heart(seed=1)), "audio/wav")), ("files", ("alia_MV.wav", wav(heart(seed=2)), "audio/wav")),
                 ("files", ("notes.txt", b"not audio", "text/plain"))]
        whose = keep("files_whose", c.post(f"/v1/chats/{paper['id']}/files", files=files, headers=h))
        keep("say_whose", c.post(f"/v1/chats/{paper['id']}/messages", json={"text": whose["messages"][2]["data"]["options"][0]}, headers=h))

        adult_chat = c.post("/v1/chats", headers=h).json()
        claude.script = [call("report_symptoms", {"symptoms": ["chest_pain"], "risk_factors": [], "summary": "Давит в груди полчаса."}), text("Позвоните 103.")]
        keep("say_urgent", c.post(f"/v1/chats/{adult_chat['id']}/messages", json={"text": "Давит в груди"}, headers=h))
        claude.script = [text("Прикрепите записи.")]
        c.post(f"/v1/chats/{adult_chat['id']}/check", json={"person_id": me["id"], "symptoms": []}, headers=h)
        claude.script = [text("Ритм ровный.")]
        files = [("files", (f"r{i}.wav", wav(heart(bpm=72, seed=i)), "audio/wav")) for i in range(4)]
        rec = c.post(f"/v1/chats/{adult_chat['id']}/recordings", data={"sites": "AV,PV,TV,MV"}, files=files, headers=h).json()
        rid = next(m for m in rec["messages"] if m["kind"] == "analysis")["data"]["result_id"]
        keep("result_adult", c.get(f"/v1/results/{rid}", headers=h))
        keep("results", c.get("/v1/results", headers=h))
        claude.script = [text("Прикрепите записи.")]
        c.post(f"/v1/chats/{adult_chat['id']}/check", json={"person_id": me["id"], "symptoms": []}, headers=h)
        keep("error_bad_audio", c.post(f"/v1/chats/{adult_chat['id']}/recordings", files=[("files", ("x.wav", b"nope", "audio/wav"))], headers=h))

    OUT.mkdir(parents=True, exist_ok=True)
    assert saved["error_bad_audio"]["error"]["code"] == "unreadable_audio", saved["error_bad_audio"]
    for name, value in saved.items():
        (OUT / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(saved)} fixtures -> {OUT}")


if __name__ == "__main__":
    main()
