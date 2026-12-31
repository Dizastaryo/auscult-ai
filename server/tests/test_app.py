"""The app's server end to end: WhatsApp login, family, chat with a scripted Claude, recordings, results, admin panel API.
Claude and the WhatsApp bridge are replaced by fakes; the models are the small real networks of test_api."""
import copy
import json
from datetime import date, timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from heartapi import assistant as assistant_mod
from fastapi.responses import JSONResponse

from heartapi.analysis import Refusal
from heartapi.app import create_app
from heartapi.db import LoginRequest, now
from heartapi.settings import Settings
from test_api import heart, models, sounds_that_are_not_a_heart, wav  # noqa: F401  (models is a fixture)

SECRET = "bridge-secret"
ADMIN = ("admin", "correct horse battery")


class FakeClaude:
    """Answers from a script; every request is kept, so the tests can check what Claude would have seen."""

    def __init__(self):
        self.script: list = []
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    async def create(self, **kw):
        self.requests.append(copy.deepcopy(kw))
        step = self.script.pop(0)
        if callable(step):                       # an answer that depends on what came back (an id the server made)
            step = step(kw)
        if isinstance(step, Exception):
            raise step
        return step


def text(t: str, think: bool = True):
    blocks = ([{"type": "thinking", "thinking": "", "signature": "sig"}] if think else []) + [{"type": "text", "text": t}]
    return SimpleNamespace(stop_reason="end_turn", content=blocks)


def call(name: str, args: dict, say: str = "", n: int = 0):
    blocks = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    if say:
        blocks.append({"type": "text", "text": say})
    blocks.append({"type": "tool_use", "id": f"toolu_{name}_{n}", "name": name, "input": args})
    return SimpleNamespace(stop_reason="tool_use", content=blocks)


class FakeBridge:
    def __init__(self):
        self.state = {"state": "connected", "qr": None, "phone": "+77000000001"}
        self.commands = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["x-bridge-secret"] == SECRET
        if request.method == "GET" and request.url.path == "/status":
            return httpx.Response(200, json=self.state)
        self.commands.append(request.url.path)
        return httpx.Response(200, json={"ok": True})


@pytest.fixture()
def world(models, tmp_path):
    claude, bridge = FakeClaude(), FakeBridge()
    cfg = Settings.from_env(models_dir=models, data_dir=tmp_path, database_url=f"sqlite:///{(tmp_path / 'a.db').as_posix()}", api_key=None,
                            bridge_url="http://bridge", bridge_secret=SECRET, wa_number="77000000001", admin_login=ADMIN[0],
                            admin_password=ADMIN[1], demo_code="2468")
    with TestClient(create_app(settings=cfg, claude=claude, bridge_transport=httpx.MockTransport(bridge.handler), panel=tmp_path / "none")) as c:
        yield SimpleNamespace(c=c, claude=claude, bridge=bridge, tmp=tmp_path)


def login(c, phone="+77011234567") -> dict:
    s = c.post("/v1/auth/whatsapp").json()
    r = c.post("/internal/whatsapp/incoming", json={"phone": phone, "code": s["code"]}, headers={"x-bridge-secret": SECRET})
    assert r.json()["result"] == "verified"
    p = c.get(f"/v1/auth/whatsapp/{s['id']}", headers={"x-login-secret": s["secret"]}).json()
    return {"Authorization": f"Bearer {p['token']}"}


def admin_headers(c) -> dict:
    return {"Authorization": "Bearer " + c.post("/admin/api/login", json={"login": ADMIN[0], "password": ADMIN[1]}).json()["token"]}


def valid_conversation(messages: list[dict]) -> None:
    """The API's rules for what we send: first a user message, a system message after a user one and before an assistant one,
    every tool call answered in the next message."""
    assert messages[0]["role"] == "user"
    for i, m in enumerate(messages):
        if m["role"] == "system":
            assert messages[i - 1]["role"] == "user" and (i + 1 == len(messages) or messages[i + 1]["role"] == "assistant")
        if m["role"] == "assistant" and isinstance(m["content"], list):
            ids = [b["id"] for b in m["content"] if b.get("type") == "tool_use"]
            if ids:
                answered = [b["tool_use_id"] for b in messages[i + 1]["content"] if b.get("type") == "tool_result"]
                assert answered == ids


# ---------- login

def test_whatsapp_login(world):
    c = world.c
    s = c.post("/v1/auth/whatsapp").json()
    assert len(s["code"]) == 6 and s["number"] == "77000000001" and s["link"].startswith("https://wa.me/77000000001?text=")
    poll = lambda secret=s["secret"]: c.get(f"/v1/auth/whatsapp/{s['id']}", headers={"x-login-secret": secret})
    assert poll().json()["status"] == "pending" and poll("wrong").status_code == 404
    hook = lambda code, phone="+7 701 123 45 67", secret=SECRET: c.post("/internal/whatsapp/incoming", json={"phone": phone, "code": code},
                                                                       headers={"x-bridge-secret": secret})
    assert hook(s["code"], secret="nope").status_code == 401
    assert hook("000000" if s["code"] != "000000" else "111111").json()["result"] == "unknown"
    assert hook(s["code"]).json() == {"result": "verified", "reply": "Готово, номер подтверждён. Вернитесь в приложение Tyńda."}
    first = poll().json()
    assert first["status"] == "verified" and first["user"]["phone"] == "+77011234567" and first["token"]
    assert poll().json() == {"status": "used", "expires_in": 0, "token": None, "user": None}      # handed out exactly once
    me = c.get("/v1/me", headers={"Authorization": f"Bearer {first['token']}"}).json()
    assert me["user"]["phone"] == "+77011234567" and me["people"] == []
    assert c.get("/v1/me").status_code == 401 and c.get("/v1/me", headers={"Authorization": "Bearer x"}).status_code == 401


def test_expired_code_and_guessing_limit(world):
    c = world.c
    s = c.post("/v1/auth/whatsapp").json()
    with c.app.state.db.session() as db:
        db.get(LoginRequest, s["id"]).expires_at = now() - timedelta(seconds=1)
    hook = lambda code, phone: c.post("/internal/whatsapp/incoming", json={"phone": phone, "code": code}, headers={"x-bridge-secret": SECRET}).json()
    assert hook(s["code"], "+77019999999")["result"] == "expired"
    assert c.get(f"/v1/auth/whatsapp/{s['id']}", headers={"x-login-secret": s["secret"]}).json()["status"] == "expired"
    for i in range(5):
        assert hook(f"99999{i}", "+77015555555")["result"] == "unknown"
    fresh = c.post("/v1/auth/whatsapp").json()
    assert hook(fresh["code"], "+77015555555") == {"result": "limited", "reply": None}     # even the right code: this number guessed


def test_login_refused_while_whatsapp_is_down(world):
    world.bridge.state = {"state": "qr", "qr": "2@abc", "phone": None}
    c = world.c
    c.app.state.bridge._cache = None
    r = c.post("/v1/auth/whatsapp")
    assert r.status_code == 503 and r.json()["error"]["code"] == "whatsapp_unavailable"


def test_demo_login(world):
    c = world.c
    assert c.post("/v1/auth/demo", json={"code": "1111"}).status_code == 401
    r = c.post("/v1/auth/demo", json={"code": "2468"}).json()
    assert r["user"]["is_demo"] and r["token"]
    h = admin_headers(c)
    c.put("/admin/api/settings", json={"demo_login": False}, headers=h)
    assert c.post("/v1/auth/demo", json={"code": "2468"}).status_code == 404


def test_consent_is_recorded_once(world):
    c = world.c
    h = login(c)
    assert c.get("/v1/me", headers=h).json()["user"]["consent"] is None
    assert c.patch("/v1/me", json={"consent": "2026-12"}, headers=h).json()["user"]["consent"] == "2026-12"
    c.patch("/v1/me", json={"consent": "2026-12"}, headers=h)
    audit = c.get("/admin/api/audit", headers=admin_headers(c)).json()
    rows = audit["items"] if isinstance(audit, dict) else audit
    assert sum(1 for a in rows if a.get("action") == "consent") == 1


def test_login_options(world):
    c = world.c
    assert c.get("/v1/auth/options").json() == {"whatsapp": True, "demo": True, "mock": False}
    world.bridge.state = {"state": "qr", "qr": "x", "phone": None}
    c.app.state.bridge._cache = None
    c.put("/admin/api/settings", json={"demo_login": False}, headers=admin_headers(c))
    assert c.get("/v1/auth/options").json() == {"whatsapp": False, "demo": False, "mock": False}


def test_samples_page(tmp_path):
    from fastapi import FastAPI
    from heartapi import samples
    (tmp_path / "a_AV.wav").write_bytes(b"RIFF")
    (tmp_path / "secret.txt").write_text("no")
    (tmp_path / "index.json").write_text('{"source": "CirCor", "sets": [{"title": "Ребёнок", "files": ["a_AV.wav", "missing.wav"]}]}',
                                         encoding="utf-8")
    app = FastAPI()
    app.add_exception_handler(Refusal, lambda r, e: JSONResponse(status_code=e.status, content={"error": e.code}))
    samples.mount(app, tmp_path)
    c = TestClient(app)
    page = c.get("/samples").text
    assert "a_AV.wav" in page and "missing.wav" not in page and "CirCor" in page
    assert c.get("/samples/a_AV.wav").content == b"RIFF"
    assert c.get("/samples/secret.txt").status_code == 404
    assert c.get("/samples/..%2Findex.json").status_code == 404
    samples.mount(empty := FastAPI(), tmp_path / "none")
    empty.add_exception_handler(Refusal, lambda r, e: JSONResponse(status_code=e.status, content={}))
    assert TestClient(empty).get("/samples").status_code == 404


# ---------- family

def test_family(world):
    c = world.c
    h = login(c)
    y = date.today().year
    alia = c.post("/v1/people", json={"name": "Алия", "relation": "child", "birth_year": y - 6, "birth_month": 3}, headers=h).json()
    assert alia["branch"] == "child" and alia["model"] == "детская" and alia["age"].endswith(("лет", "года", "год"))
    baby = c.post("/v1/people", json={"name": "Малыш", "relation": "child", "birth_year": y - 1}, headers=h)
    assert baby.status_code == 422 and baby.json()["error"]["code"] == "bad_birth"       # under three: the month is needed
    me = c.post("/v1/people", json={"name": "Айгерим", "relation": "self", "birth_year": y - 34}, headers=h).json()
    assert me["branch"] == "adult" and me["reliability"] == "limited"
    other = login(c, "+77020000000")
    assert c.delete(f"/v1/people/{alia['id']}", headers=other).status_code == 404       # someone else's family is invisible
    assert [p["name"] for p in c.get("/v1/people", headers=h).json()] == ["Алия", "Айгерим"]


# ---------- chat with Claude

def test_chat_check_and_result(world):
    c, claude = world.c, world.claude
    h = login(c)
    y = date.today().year
    chat = c.post("/v1/chats", headers=h).json()
    assert chat["messages"][0]["kind"] == "text" and "ИИ-помощник" in chat["messages"][0]["text"]

    claude.script = [call("list_people", {}),
                     call("save_person", {"person_id": None, "name": "Алия", "relation": "child", "birth_year": y - 6, "birth_month": 3}),
                     call("show_choices", {"options": ["Быстро устаёт", "Синеют губы", "Ничего из этого"], "multiple": True},
                          say="Алии 6 лет, поэтому послушает детская модель. Замечали ли вы что-то из этого?"),
                     text("")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Хочу проверить дочку Алию, ей 6"}, headers=h).json()["messages"]
    assert [(m["role"], m["kind"]) for m in r] == [("user", "text"), ("assistant", "person"), ("assistant", "text"), ("assistant", "choices")]
    assert r[3]["data"] == {"options": ["Быстро устаёт", "Синеют губы", "Ничего из этого"], "multiple": True}
    first = claude.requests[0]
    assert first["messages"][1]["role"] == "system" and "Today is" in first["messages"][1]["content"]
    assert first["model"] == "claude-sonnet-5-5" and first["fallbacks"] == "default" and all(t["strict"] for t in first["tools"])
    person_id = c.get("/v1/people", headers=h).json()[0]["id"]

    claude.script = [call("report_symptoms", {"symptoms": ["fatigue"], "risk_factors": ["prematurity"],
                                              "summary": "Быстро устаёт на прогулках последние два месяца. Родилась на 35-й неделе."}),
                     call("request_recordings", {"person_id": person_id, "symptoms": ["fatigue"]}, say="Отмечу «быстро устаёт»."),
                     text("Прикрепите записи: лучше все четыре точки.")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Быстро устаёт"}, headers=h).json()["messages"]
    assert [(m["role"], m["kind"]) for m in r] == [("user", "text"), ("assistant", "text"), ("assistant", "record_request"), ("assistant", "text")]
    card = r[2]["data"]
    assert card["person"] == "Алия" and card["branch"] == "child" and card["sites"] == ["AV", "PV", "TV", "MV"]

    weak = {"person_id": None, "urgency": "routine", "specialist": "pediatrician", "tests": [{"code": "ecg", "why": "ритм"}],
            "summary": "Усталость стоит проверить."}
    claude.script = [call("give_plan", weak, say="Айгерим, вот что показала проверка Алии."), text("")]
    files = [("files", (f"r{i}.wav", wav(heart(murmur=i == 0, seed=i)), "audio/wav")) for i in range(2)]
    r = c.post(f"/v1/chats/{chat['id']}/recordings", data={"sites": "PV,MV"}, files=files, headers=h)
    assert r.status_code == 200, r.text
    rows = r.json()["messages"]
    assert [m["kind"] for m in rows] == ["recordings", "analysis", "text", "plan"]
    verdict = rows[1]["data"]
    plan = rows[3]["data"]                    # a child who tires quickly: the safety net raises a weak plan, whatever the sound showed
    assert plan["urgency"] == "weeks" and plan["specialist"] == "pediatric_cardiologist" and plan["person"] == "Алия"
    assert [t["code"] for t in plan["tests"]][:2] == ["ecg", "echo"] and plan["tests"][0]["why"] == "ритм"
    assert plan["result_id"] == verdict["result_id"] and "raised" not in plan
    answer = json.loads(claude.requests[-1]["messages"][-1]["content"][0]["content"])
    assert answer["raised_by_safety_rules"] == {"urgency": True, "tests": ["echo"]}
    assert verdict["branch"] == "child" and verdict["verdict"] in {"no_signs", "unclear", "signs"} and verdict["person"] == "Алия"
    last = claude.requests[-1]["messages"]
    told = [m for m in last if m["role"] == "system" and m["content"].startswith("Analysis result")][-1]
    sent = json.loads(told["content"].split("\n", 1)[1])
    assert sent["child"]["verdict"] == verdict["child"]["verdict"]
    assert sent["told"] == {"symptoms": ["fatigue"], "risk_factors": ["prematurity"],
                            "summary": "Быстро устаёт на прогулках последние два месяца. Родилась на 35-й неделе."}

    # the conversation is only ever appended to: each request starts with the whole previous one
    for a, b in zip(claude.requests, claude.requests[1:]):
        assert b["messages"][:len(a["messages"])] == a["messages"]
    valid_conversation(last)

    detail = c.get(f"/v1/results/{verdict['result_id']}", headers=h).json()
    assert len(detail["envelopes"]) == 2 and len(detail["envelopes"][0]) == 400 and not detail["audio"]
    assert detail["analysis"]["recordings"][0]["site"] == "PV"
    assert detail["plan"]["urgency"] == "weeks" and detail["anamnesis"]["risk_factors"] == ["prematurity"]
    listed = c.get("/v1/chats", headers=h).json()[0]
    assert listed["verdict"] == verdict["verdict"] and listed["person"] == "Алия" and listed["pending"] is None
    again = c.post(f"/v1/chats/{chat['id']}/recordings", files=files[:1], headers=h)
    assert again.status_code == 409          # a new request for recordings is needed first


def test_urgent_symptom_is_decided_by_code(world):
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    claude.script = [call("report_symptoms", {"symptoms": ["chest_pain"], "risk_factors": [], "summary": "Давит в груди полчаса."}), text("Пожалуйста, позвоните 103 прямо сейчас.")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Давит в груди уже полчаса"}, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["text", "urgent", "text"] and r[1]["data"] == {"reasons": ["chest_pain"]}
    result = json.loads(claude.requests[-1]["messages"][-1]["content"][0]["content"])
    assert result["urgent"] is True
    claude.script = [call("report_symptoms", {"symptoms": ["chest_pain"], "risk_factors": [], "summary": "Давит в груди полчаса."}), text("Звоните 103.")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Всё ещё давит"}, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["text", "text"]          # the card is shown once per chat


def test_assistant_failure_keeps_the_conversation_valid(world):
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    claude.script = [call("list_people", {}), RuntimeError("network")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Привет"}, headers=h).json()["messages"]
    assert r[-1]["text"] == assistant_mod.FAILED
    claude.script = [text("Здравствуйте! Кого проверяем?")]
    c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Привет ещё раз"}, headers=h)
    msgs = claude.requests[-1]["messages"]
    valid_conversation(msgs)
    assert msgs[-1] == {"role": "user", "content": "Привет ещё раз"}


def test_refusal_and_off_topic(world):
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    claude.script = [SimpleNamespace(stop_reason="refusal", content=[], stop_details=None)]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "какой курс доллара"}, headers=h).json()["messages"]
    assert r[-1]["text"] == assistant_mod.REFUSED


def test_check_without_assistant(world):
    """The check works from buttons when Claude is unavailable: fixed texts instead of explanations."""
    c = world.c
    h = login(c)
    c.put("/admin/api/settings", json={"assistant_enabled": False}, headers=admin_headers(c))
    y = date.today().year
    me = c.post("/v1/people", json={"name": "Айгерим", "relation": "self", "birth_year": y - 55}, headers=h).json()
    chat = c.post("/v1/chats", headers=h).json()
    r = c.post(f"/v1/chats/{chat['id']}/check", json={"person_id": me["id"], "symptoms": ["palpitations"]}, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["text", "record_request", "text"] and r[1]["data"]["branch"] == "adult"
    files = [("files", (f"r{i}.wav", wav(heart(bpm=72, seed=i)), "audio/wav")) for i in range(4)]
    r = c.post(f"/v1/chats/{chat['id']}/recordings", data={"sites": "AV,PV,TV,MV"}, files=files, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["recordings", "analysis", "text"]
    assert r[1]["data"]["adult"]["rhythm"] == "regular" and 60 <= r[1]["data"]["adult"]["pulse_bpm"] <= 80
    assert world.claude.requests == []
    urgent = c.post(f"/v1/chats/{chat['id']}/check", json={"person_id": me["id"], "symptoms": ["fainting"]}, headers=h).json()["messages"]
    assert [m["kind"] for m in urgent] == ["text", "urgent", "text"]


def test_bad_recording_keeps_the_request_open(world):
    c = world.c
    h = login(c)
    y = date.today().year
    p = c.post("/v1/people", json={"name": "Алия", "relation": "child", "birth_year": y - 6, "birth_month": 1}, headers=h).json()
    c.put("/admin/api/settings", json={"assistant_enabled": False}, headers=admin_headers(c))
    chat = c.post("/v1/chats", headers=h).json()
    c.post(f"/v1/chats/{chat['id']}/check", json={"person_id": p["id"]}, headers=h)
    r = c.post(f"/v1/chats/{chat['id']}/recordings", files=[("files", ("x.wav", b"not audio", "audio/wav"))], headers=h)
    assert r.status_code == 422 and r.json()["error"]["code"] == "unreadable_audio"
    assert c.get(f"/v1/chats/{chat['id']}", headers=h).json()["pending"]["person_id"] == p["id"]


def test_kept_audio_and_deleting_everything(world):
    c = world.c
    h = login(c)
    c.patch("/v1/me", json={"keep_audio": True, "name": "Айгерим"}, headers=h)
    c.put("/admin/api/settings", json={"assistant_enabled": False}, headers=admin_headers(c))
    y = date.today().year
    p = c.post("/v1/people", json={"name": "Алия", "relation": "child", "birth_year": y - 6, "birth_month": 1}, headers=h).json()
    chat = c.post("/v1/chats", headers=h).json()
    c.post(f"/v1/chats/{chat['id']}/check", json={"person_id": p["id"]}, headers=h)
    r = c.post(f"/v1/chats/{chat['id']}/recordings", files=[("files", ("a.wav", wav(heart()), "audio/wav"))], headers=h).json()
    rid = r["messages"][1]["data"]["result_id"]
    audio = c.get(f"/v1/results/{rid}/audio/0", headers=h)
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert (world.tmp / "audio" / rid / "0.wav").exists()
    assert c.delete("/v1/me", headers=h).status_code == 204
    assert not (world.tmp / "audio" / rid).exists() and c.get("/v1/me", headers=h).status_code == 401
    with c.app.state.db.session() as s:
        from heartapi.db import Chat, Person, Result
        assert s.query(Result).count() == 0 and s.query(Chat).count() == 0 and s.query(Person).count() == 0


# ---------- admin

def test_admin_panel_api(world):
    c = world.c
    assert c.post("/admin/api/login", json={"login": ADMIN[0], "password": "wrong"}).status_code == 401
    assert c.get("/admin/api/overview").status_code == 401
    a = admin_headers(c)
    h = login(c)
    users = c.get("/admin/api/users", headers=a).json()
    assert users["total"] == 1 and users["items"][0]["phone"] == "+7 701 ••• 45 67"
    uid = users["items"][0]["id"]
    assert c.get(f"/admin/api/users/{uid}", headers=a).json()["phone_full"] == "+77011234567"
    assert c.get("/admin/api/users?q=4567", headers=a).json()["total"] == 1 and c.get("/admin/api/users?q=zzz", headers=a).json()["total"] == 0

    c.post(f"/admin/api/users/{uid}/block", json={"blocked": True}, headers=a)
    assert c.get("/v1/me", headers=h).status_code == 401          # sessions are dropped with the block
    s = c.post("/v1/auth/whatsapp").json()
    assert c.post("/internal/whatsapp/incoming", json={"phone": "+77011234567", "code": s["code"]},
                  headers={"x-bridge-secret": SECRET}).json()["result"] == "blocked"
    c.post(f"/admin/api/users/{uid}/block", json={"blocked": False}, headers=a)

    o = c.get("/admin/api/overview", headers=a).json()
    assert o["users"]["total"] == 1 and len(o["series"]) == 14 and o["whatsapp"]["state"] == "connected" and o["assistant"]
    w = c.get("/admin/api/whatsapp", headers=a).json()
    assert w["bridge"]["phone"] == "+77000000001" and w["recent"][0]["phone"] in {"—", "+7 701 ••• 45 67"}
    assert c.post("/admin/api/whatsapp/logout", headers=a).status_code == 200 and world.bridge.commands == ["/logout"]
    assert c.post("/admin/api/whatsapp/format", headers=a).status_code == 404
    assert c.put("/admin/api/settings", json={"nope": True}, headers=a).status_code == 422
    sysinfo = c.get("/admin/api/system", headers=a).json()
    assert sysinfo["answers"] == {"child": True, "adult_rhythm": True, "adult_pump": True} and sysinfo["assistant"]["model"] == "claude-sonnet-5-5"
    actions = [x["action"] for x in c.get("/admin/api/audit", headers=a).json()["items"]]
    assert {"admin_login", "user_blocked", "user_unblocked", "whatsapp_logout", "signup", "login"} <= set(actions)
    assert c.delete(f"/admin/api/users/{uid}", headers=a).status_code == 204
    assert c.get("/admin/api/users", headers=a).json()["total"] == 0


def test_panel_route(world):
    c = world.c
    assert c.get("/admin").status_code == 503                           # not built in this test
    r = c.get("/admin/api/nothing")
    assert r.status_code in {401, 404} and "error" in r.json()


def test_bare_api_still_needs_its_key(models, tmp_path):
    cfg = Settings.from_env(models_dir=models, data_dir=tmp_path, database_url=f"sqlite:///{(tmp_path / 'b.db').as_posix()}", api_key="k")
    with TestClient(create_app(settings=cfg, panel=tmp_path)) as c:
        assert c.get("/v1/info").status_code == 401 and c.get("/v1/info", headers={"x-api-key": "k"}).status_code == 200
        assert c.post("/v1/auth/demo", json={"code": "x"}).status_code == 404      # the app's routes do not use the model key


def test_notes_to_itself_are_not_shown(world):
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    claude.script = [call("list_people", {}, say="Born March, 6 years old now -> 2020."), text("Как зовут ребёнка?")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Хочу проверить дочь"}, headers=h).json()["messages"]
    assert [m["text"] for m in r[1:]] == ["Как зовут ребёнка?"]
    assert claude.requests[-1]["messages"][2]["content"][1]["text"].startswith("Born March")     # Claude still sees its own note
    assert not assistant_mod.is_note("Отмечу «быстро устаёт».") and assistant_mod.is_note("ok -> 2020")


def test_choices_once_and_under_the_question(world):
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    nine = ["Боль в груди", "Обмороки", "Сильная одышка", "Синие губы", "Сердцебиение", "Отёки", "Одышка при нагрузке", "Быстро устаёт",
            "Ничего из этого"]
    claude.script = [call("show_choices", {"options": nine, "multiple": True}, say="Что из этого замечали?"),
                     text("Митральная (MV)")]               # what the model once wrote for the person after its own question
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Проверим дочь"}, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["text", "text", "choices"]
    assert r[1]["text"] == "Что из этого замечали?"
    shown = r[-1]["data"]["options"]
    assert shown == nine[:7] + ["Ничего из этого"]        # at most 8, and the way out is never cut
    assert len(claude.script) == 1                         # the turn ended at the buttons: the model was not asked to go on
    claude.script = [text("Понятно.")]
    c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Быстро устаёт"}, headers=h)
    valid_conversation(claude.requests[-1]["messages"])


def test_verdict_first_then_the_explanation(world):
    """explain=later: the verdict comes back as soon as the models are done; the assistant's words follow on a second request, once."""
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    person = c.post("/v1/people", json={"name": "Алия", "relation": "child", "birth_year": date.today().year - 6, "birth_month": 3},
                    headers=h).json()
    claude.script = [text("Прикрепите записи.")]
    c.post(f"/v1/chats/{chat['id']}/check", json={"person_id": person["id"], "symptoms": []}, headers=h)
    before = len(claude.requests)
    files = [("files", ("r.wav", wav(heart(seed=1)), "audio/wav"))]
    r = c.post(f"/v1/chats/{chat['id']}/recordings?explain=later", files=files, headers=h).json()
    assert [m["kind"] for m in r["messages"]] == ["recordings", "analysis"] and r["explain"] is True
    assert len(claude.requests) == before                          # Claude was not asked yet
    plan = {"person_id": None, "urgency": "routine", "specialist": "pediatrician", "tests": [], "summary": "Планово."}
    claude.script = [call("give_plan", plan), text("Признаков не найдено. Покажите Алию педиатру при плановом осмотре.")]
    out = c.post(f"/v1/chats/{chat['id']}/explain", headers=h).json()["messages"]
    assert [m["kind"] for m in out] == ["text", "plan"]
    assert c.post(f"/v1/chats/{chat['id']}/explain", headers=h).json()["messages"] == []      # only once
    valid_conversation(claude.requests[-1]["messages"])
    stored = c.get(f"/v1/chats/{chat['id']}", headers=h).json()["messages"]
    assert [m["kind"] for m in stored][-4:] == ["recordings", "analysis", "text", "plan"]


def test_mock_login_only_when_switched_on(world, models, tmp_path):
    """TEMPORARY mock login: off by default (404); with AUTH_MOCK it signs in one test account, which then works like any other."""
    assert world.c.post("/v1/auth/mock").status_code == 404
    cfg = Settings.from_env(models_dir=models, data_dir=tmp_path / "m", database_url=f"sqlite:///{(tmp_path / 'm.db').as_posix()}",
                            api_key=None, bridge_url="http://bridge", bridge_secret=SECRET, admin_login=None, admin_password=None,
                            demo_code=None, auth_mock=True)
    with TestClient(create_app(settings=cfg, claude=FakeClaude(), bridge_transport=httpx.MockTransport(FakeBridge().handler),
                               panel=tmp_path / "none")) as c:
        assert c.get("/v1/auth/options").json()["mock"] is True
        first = c.post("/v1/auth/mock").json()
        again = c.post("/v1/auth/mock").json()
        assert first["user"]["phone"] == "+77777777777" and first["user"]["id"] == again["user"]["id"]
        assert c.get("/v1/me", headers={"Authorization": f"Bearer {again['token']}"}).status_code == 200


def test_files_straight_into_the_chat(world):
    """Paperclip: each file is checked at once; the app asks whose they are with the family as buttons, without the assistant; a tap
    starts the analysis and the verdict comes back first; the assistant explains it next. Points come from the names, nobody is asked."""
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    y = date.today().year
    alia = c.post("/v1/people", json={"name": "Алия", "relation": "child", "birth_year": y - 6, "birth_month": 3}, headers=h).json()
    c.post("/v1/people", json={"name": "Диас", "relation": "self", "birth_year": y - 22}, headers=h)
    files = [("files", ("alia_AV.wav", wav(heart(seed=1)), "audio/wav")), ("files", ("AUD-0001.wav", wav(heart(seed=2)), "audio/wav")),
             ("files", ("notes.txt", b"not audio", "text/plain")),
             ("files", ("voice.wav", wav(sounds_that_are_not_a_heart()["voice"], sr=8000), "audio/wav"))]
    r = c.post(f"/v1/chats/{chat['id']}/files", data={"text": "Вот записи"}, files=files, headers=h).json()["messages"]
    assert [(m["role"], m["kind"]) for m in r] == [("user", "files"), ("assistant", "text"), ("assistant", "choices")]
    assert claude.requests == []                                                       # the app's question, at once
    sent = r[0]["data"]["files"]
    assert [f["point"] for f in sent] == ["AV", None, None, None]
    assert [f["problem"] for f in sent] == [None, None, "это не звукозапись", "не похоже на сердце: голос, музыка или гудок"]
    assert r[1]["text"] == "Чьи это записи?" and r[2]["data"]["options"] == ["Алия, 6 лет", "Диас, 22 года", "Другой человек"]

    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Алия, 6 лет"}, headers=h).json()
    assert r["explain"] is True and [m["kind"] for m in r["messages"]] == ["text", "analysis"]
    card = r["messages"][1]["data"]
    assert card["person"] == "Алия" and [x["site"] for x in card["recordings"]] == ["AV", None]
    assert claude.requests == []                                                       # the verdict before any words
    assert not any((world.tmp / "uploads" / chat["id"]).iterdir())                     # analysed files are gone

    claude.script = [call("ask", {"topic": "complaints", "person_id": alia["id"], "language": "ru"}, say="По звуку признаков не найдено.")]
    words = c.post(f"/v1/chats/{chat['id']}/explain", headers=h).json()["messages"]
    assert [m["kind"] for m in words] == ["text", "choices"]
    assert words[0]["text"] == "По звуку признаков не найдено.\n\nЧто из этого замечали у ребёнка?"
    assert words[1]["data"]["options"][0] == "Устаёт или потеет при кормлении или игре" and words[1]["data"]["options"][-1] == "Ничего из этого"
    seen = claude.requests[-1]["messages"]
    valid_conversation(seen)
    assert "Чьи это записи?" in json.dumps(seen, ensure_ascii=False) and "Analysis result" in seen[-1]["content"]
    assert c.post(f"/v1/chats/{chat['id']}/explain", headers=h).json()["messages"] == []                # once
    assert c.get("/v1/chats", headers=h).json()[0]["title"] == "Алия: проверка"


def test_files_of_someone_new(world):
    """"Другой человек": the assistant finds out who, saves them, analyses the waiting files; the answer comes as after the card."""
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    c.post("/v1/people", json={"name": "Диас", "relation": "self", "birth_year": date.today().year - 22}, headers=h)
    r = c.post(f"/v1/chats/{chat['id']}/files", files=[("files", ("a.wav", wav(heart(seed=6)), "audio/wav"))], headers=h).json()
    fid = r["messages"][0]["data"]["files"][0]["file_id"]
    claude.script = [text("Как зовут и какого года рождения?")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Другой человек"}, headers=h).json()
    assert "explain" not in r and "someone not saved in the family" in claude.requests[-1]["messages"][-1]["content"]
    saved = lambda kw: call("analyze_files", {"person_id": json.loads(kw["messages"][-1]["content"][0]["content"])["person"]["id"],
                                              "file_ids": [fid], "symptoms": []}, n=1)
    claude.script = [call("save_person", {"person_id": None, "name": "Мама", "relation": "other", "birth_year": 1965, "birth_month": None}),
                     saved, text("Вот что показала запись мамы.")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Мама, 1965"}, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["text", "person", "analysis", "text"] and r[2]["data"]["person"] == "Мама"
    valid_conversation(claude.requests[-1]["messages"])


def test_files_before_the_family_and_files_that_are_not_a_heart(world):
    """Nobody saved yet: the assistant asks whose at once and cannot analyse before the answer. No file that can be analysed: the
    assistant says why, and nobody is asked whose they are."""
    c, claude = world.c, world.claude
    h = login(c)
    chat = c.post("/v1/chats", headers=h).json()
    claude.script = [call("analyze_files", {"person_id": "x", "file_ids": ["nope"], "symptoms": []}), text("Чьи это записи?")]
    r = c.post(f"/v1/chats/{chat['id']}/files", files=[("files", ("a.wav", wav(heart(seed=7)), "audio/wav"))], headers=h).json()
    assert [m["kind"] for m in r["messages"]] == ["files", "text"]
    assert "Nobody is saved in the family" in claude.requests[0]["messages"][-1]["content"]
    refused = json.loads(claude.requests[-1]["messages"][-1]["content"][0]["content"])
    assert refused["analyzed"] is False and "ask whose" in refused["reason"]                 # not on a guess

    other = c.post("/v1/chats", headers=h).json()
    claude.script = [text("Это не похоже на запись сердца.")]
    noise = [("files", (f"{k}.wav", wav(x, sr=8000), "audio/wav")) for k, x in sounds_that_are_not_a_heart().items()]
    r = c.post(f"/v1/chats/{other['id']}/files", files=noise, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["files", "text"] and all(f["problem"] for f in r[0]["data"]["files"])
    assert "No file can be analysed" in claude.requests[-1]["messages"][-1]["content"]


def test_fixed_questions_and_the_language_of_the_app_question(world):
    """The complaints are asked with fixed words for the age and the language; the app's own question follows the language the
    person writes in, not the interface."""
    c, claude = world.c, world.claude
    h = {**login(c), "Accept-Language": "kk"}
    y = date.today().year
    dias = c.post("/v1/people", json={"name": "Диас", "relation": "self", "birth_year": y - 22}, headers=h).json()
    chat = c.post("/v1/chats", headers=h).json()
    claude.script = [call("ask", {"topic": "complaints", "person_id": dias["id"], "language": "kk"})]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Сәлем, жүрегімді тексергім келеді"}, headers=h).json()["messages"]
    assert [m["kind"] for m in r] == ["text", "text", "choices"]
    assert r[1]["text"] == "Мыналардың қайсысы мазалайды?" and r[2]["data"]["options"][0] == "Кеудедегі ауырсыну немесе қысылу"
    assert r[2]["data"]["multiple"] and r[2]["data"]["options"][-1] == "Ешқайсысы"
    assert len(claude.requests) == 1                                       # the turn ends at the buttons: the person answers
    files = [("files", ("a.wav", wav(heart(seed=8)), "audio/wav"))]
    r = c.post(f"/v1/chats/{chat['id']}/files", files=files, headers=h).json()["messages"]
    assert r[1]["text"] == "Бұл кімнің жазбалары?" and r[2]["data"]["options"] == ["Диас, 22 жас", "Басқа адам"]

    ru = c.post("/v1/chats", headers=h).json()
    claude.script = [text("Кого проверяем?")]
    c.post(f"/v1/chats/{ru['id']}/messages", json={"text": "Здравствуйте"}, headers=h)
    r = c.post(f"/v1/chats/{ru['id']}/files", files=files, headers=h).json()["messages"]
    assert r[1]["text"] == "Чьи это записи?" and r[2]["data"]["options"] == ["Диас, 22 года", "Другой человек"]


def test_tool_schemas_follow_the_api_rules():
    """The real API refused a nullable enum ({"type": ["string", "null"], "enum": [...]}) and the whole chat went silent; the fake
    Claude in the other tests cannot see that. Every enum must be of one plain type, every object must forbid extra keys."""
    from heartapi.assistant import TOOLS

    def walk(node, where):
        if isinstance(node, dict):
            if "enum" in node:
                assert isinstance(node.get("type"), str), f"{where}: enum with type {node.get('type')}"
                assert None not in node["enum"], f"{where}: null in enum"
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False, f"{where}: extra keys allowed"
                assert set(node.get("required", [])) == set(node.get("properties", {})), f"{where}: strict tools need every key required"
            for k, v in node.items():
                walk(v, f"{where}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{where}[{i}]")

    for t in TOOLS:
        walk(t["input_schema"], t["name"])


def test_opening_the_app_does_not_fill_the_history(world):
    """Every launch asks for a new chat; until the person says something it is the same empty chat, and the history does not show it."""
    c, claude = world.c, world.claude
    h = login(c)
    first = c.post("/v1/chats", headers=h).json()
    again = c.post("/v1/chats", headers=h).json()
    assert again["id"] == first["id"] and len(again["messages"]) == 1          # one greeting, not two chats
    from heartapi import chats as chats_mod
    with c.app.state.db.session() as s:                                         # a greeting written by an earlier version
        s.query(chats_mod.Message).filter_by(chat_id=first["id"]).update({"text": "Здравствуйте! Я Auscult."})
    assert c.post("/v1/chats", headers=h).json()["messages"][0]["text"] == chats_mod.GREETING
    assert c.get("/v1/chats", headers=h).json() == []
    claude.script = [text("Кого проверяем?")]
    c.post(f"/v1/chats/{first['id']}/messages", json={"text": "Здравствуйте"}, headers=h)
    assert [x["id"] for x in c.get("/v1/chats", headers=h).json()] == [first["id"]]
    fresh = c.post("/v1/chats", headers=h).json()
    assert fresh["id"] != first["id"]                                          # once used, the next one is new
    assert [x["id"] for x in c.get("/v1/chats", headers=h).json()] == [first["id"]]


def test_complaints_belong_to_the_person(world):
    """A daughter's complaints told in a chat never go into her mother's check made later in the same chat; the chat is named after
    the one it checks, not after the first words."""
    c, claude = world.c, world.claude
    h = login(c)
    y = date.today().year
    chat = c.post("/v1/chats", headers=h).json()
    alia = c.post("/v1/people", json={"name": "Алия", "relation": "child", "birth_year": y - 6, "birth_month": 3}, headers=h).json()
    mama = c.post("/v1/people", json={"name": "Мама", "relation": "other", "birth_year": y - 61}, headers=h).json()
    claude.script = [call("report_symptoms", {"symptoms": ["fatigue"], "risk_factors": ["prematurity"], "summary": "Устаёт.",
                                              "person_id": alia["id"]}), text("Понятно.")]
    c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Дочка быстро устаёт"}, headers=h)
    claude.script = [call("request_recordings", {"person_id": mama["id"], "symptoms": []}), text("Прикрепите записи мамы.")]
    r = c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Нет, давайте лучше маму"}, headers=h).json()["messages"]
    assert next(m for m in r if m["kind"] == "record_request")["data"]["person"] == "Мама"
    assert c.get(f"/v1/chats/{chat['id']}", headers=h).json()["pending"]["symptoms"] == []        # not Алия's fatigue
    files = [("files", ("r.wav", wav(heart(seed=3)), "audio/wav"))]
    rec = c.post(f"/v1/chats/{chat['id']}/recordings?explain=later", files=files, headers=h).json()["messages"]
    rid = next(m for m in rec if m["kind"] == "analysis")["data"]["result_id"]
    told = c.get(f"/v1/results/{rid}", headers=h).json()["anamnesis"]
    assert told["symptoms"] == [] and told["risk_factors"] == []
    assert c.get("/v1/chats", headers=h).json()[0]["title"] == "Мама: проверка"


def test_kazakh_interface(world):
    """The app sends its interface language; the server greets, names, ages and refuses in it, and tells the assistant which it is."""
    c, claude = world.c, world.claude
    h = {**login(c), "Accept-Language": "kk"}
    chat = c.post("/v1/chats", headers=h).json()
    assert chat["messages"][0]["text"].startswith("Сәлеметсіз бе! Мен Tyńda")
    person = c.post("/v1/people", json={"name": "Алия", "relation": "child", "birth_year": date.today().year - 6, "birth_month": 3}, headers=h).json()
    assert person["age"] == "6 жас" and person["model"] == "балалар"
    assert c.get("/v1/chats/nope", headers=h).json()["error"]["message"] == "Мұндай чат жоқ."
    claude.script = [text("Кімді тексереміз?")]
    c.post(f"/v1/chats/{chat['id']}/messages", json={"text": "Сәлем"}, headers=h)
    assert "interface language is Kazakh" in claude.requests[-1]["messages"][1]["content"]
    ru = {k: v for k, v in h.items() if k != "Accept-Language"}
    assert c.get("/v1/people", headers=ru).json()[0]["age"] == "6 лет"              # the same person, in Russian for a Russian interface


def test_the_assistant_hears_the_murmurs_loudness_only_with_a_murmur():
    """chats.brief: pulse and the murmur's loudness reach the assistant; loudness only when the murmur was heard."""
    from datetime import datetime, timezone
    from heartapi.chats import brief
    from heartapi.schemas import Analysis, ChildResult, Reliability, Zone
    def analysis(murmur, loud):
        return Analysis(id="x", created_at=datetime.now(timezone.utc), models={}, branch="child", age_years=6.0,
                        reliability=Reliability.normal, urgent=False, urgent_reasons=[], recordings=[], seconds=1.0,
                        child=ChildResult(verdict=Zone.signs, score=0.9, murmur_probability=murmur, unreadable_probability=0.0, defect=None),
                        heard={"beats": 100, "pulse_bpm": 104.6, "rr_cv": 0.05, "murmur_loud_probability": loud})
    b = brief(analysis(0.9, 0.8))
    assert b["child"]["pulse_bpm"] == 105 and b["child"]["murmur_loudness"].startswith("loud")
    assert brief(analysis(0.9, 0.2))["child"]["murmur_loudness"].startswith("soft")
    assert "murmur_loudness" not in brief(analysis(0.2, 0.8))["child"]          # no murmur heard: nothing to describe


def test_a_second_unclear_answer_is_found(world):
    """chats.earlier_unclear: an unclear result of the same person within 30 days, not this one, not someone else's, not older."""
    from datetime import timedelta
    from heartapi.chats import earlier_unclear
    from heartapi.db import Person, Result, User
    with world.c.app.state.db.session() as s:
        u = User(phone="+77010000001")
        s.add(u)
        s.flush()
        p, q = Person(user_id=u.id, name="А", relation="child", birth_year=2020), Person(user_id=u.id, name="Б", relation="child", birth_year=2019)
        s.add_all([p, q])
        s.flush()
        t = now()
        old = Result(user_id=u.id, person_id=p.id, person_name="А", branch="child", verdict="unclear", analysis={}, envelopes=[], seconds=1.0, created_at=t - timedelta(days=40))
        s.add(old)
        s.flush()
        assert not earlier_unclear(s, u.id, p.id, t)                                   # 40 days ago: too old
        recent = Result(user_id=u.id, person_id=p.id, person_name="А", branch="child", verdict="unclear", analysis={}, envelopes=[], seconds=1.0, created_at=t - timedelta(days=3))
        other = Result(user_id=u.id, person_id=q.id, person_name="Б", branch="child", verdict="unclear", analysis={}, envelopes=[], seconds=1.0, created_at=t - timedelta(days=1))
        s.add_all([recent, other])
        s.flush()
        assert earlier_unclear(s, u.id, p.id, t)
        assert not earlier_unclear(s, u.id, p.id, t, exclude=recent.id)               # this very result does not count
        assert earlier_unclear(s, u.id, q.id, t) and not earlier_unclear(s, u.id, None, t)


def test_an_unclear_answer_says_whether_the_recording_or_the_sound_was_the_reason():
    """cardio.quality via chats.brief and chats.fallback_explain: a noisy recording names its points and asks for a better one; a clean
    one says the sound itself is borderline. The plan does not depend on it."""
    from datetime import datetime, timezone
    from heartapi.chats import FALLBACK_EXPLAIN, brief, fallback_explain
    from heartapi.i18n import KK
    from heartapi.schemas import Analysis, ChildResult, Quality, Recording, Reliability, Site, Zone
    def analysis(clarity, quality):
        recs = [Recording(site=s, duration_s=20.0, sample_rate=4000, quality=[Quality.ok], used=True, clarity=c)
                for s, c in zip((Site.AV, Site.MV), clarity)]
        return Analysis(id="x", created_at=datetime.now(timezone.utc), models={}, branch="child", age_years=6.0,
                        reliability=Reliability.normal, urgent=False, urgent_reasons=[], recordings=recs, seconds=1.0,
                        child=ChildResult(verdict=Zone.unclear, score=0.4, murmur_probability=0.3, unreadable_probability=0.0, defect=None),
                        recording_quality=quality)
    b = brief(analysis([0.31, 0.9], "poor"))
    assert b["recording_quality"] == "poor" and b["noisy_points"] == ["AV"]
    assert brief(analysis([0.8, 0.9], "good"))["noisy_points"] == []
    assert "recording_quality" not in brief(analysis([None, None], None))           # no segmentation model: nothing claimed
    assert fallback_explain("unclear", "poor") == FALLBACK_EXPLAIN["unclear_noisy"]
    assert fallback_explain("unclear", "good") == FALLBACK_EXPLAIN["unclear_clean"]
    assert fallback_explain("unclear", None) == FALLBACK_EXPLAIN["unclear"] and fallback_explain("signs", "poor") == FALLBACK_EXPLAIN["signs"]
    assert FALLBACK_EXPLAIN["unclear_noisy"] in KK and FALLBACK_EXPLAIN["unclear_clean"] in KK


def test_a_deployed_server_never_has_the_test_login():
    """docker-compose.yml switches AUTH_MOCK off itself: `environment` wins over the developer's .env."""
    from pathlib import Path
    compose = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    assert 'AUTH_MOCK: "0"' in compose


def test_a_clean_answer_under_forty_says_what_was_not_judged():
    from heartapi.chats import FALLBACK_EXPLAIN, fallback_explain
    from heartapi.i18n import KK
    young = {"adult": {"pump": {"verdict": "not_available", "reason": "under_40"}}}
    assert fallback_explain("no_signs", "good", young) == FALLBACK_EXPLAIN["no_signs_young"] and FALLBACK_EXPLAIN["no_signs_young"] in KK
    assert fallback_explain("no_signs", "good", {"adult": {"pump": {"verdict": "no_signs", "reason": None}}}) == FALLBACK_EXPLAIN["no_signs"]
    assert fallback_explain("no_signs", "good", {"child": {}, "adult": None}) == fallback_explain("no_signs", "good") == FALLBACK_EXPLAIN["no_signs"]
