"""Login through WhatsApp (reverse OTP), the demo login, sessions, and the bridge's webhook.

1. The app asks POST /v1/auth/whatsapp and gets a code, a secret and a wa.me link with the text already written.
2. The person sends that message from their own WhatsApp: whoever sends it owns the number, nothing to type or to intercept.
3. The bridge passes (sender's number, code) to POST /internal/whatsapp/incoming.
4. The app, polling GET /v1/auth/whatsapp/{id} with its secret, receives the session once. Someone who only saw the code gets nothing.
"""
from datetime import timedelta
from urllib.parse import quote

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .analysis import Refusal
from .db import Database, LoginRequest, User, UserSession, audit, now
from .i18n import t
from .security import RateLimit, digest, login_code, normalize_phone, same, token
from .settings import Settings
from .whatsapp import REPLIES

DEMO_PHONE = "+70000000000"
MOCK_PHONE = "+77777777777"            # TEMPORARY mock login (AUTH_MOCK=1): one test account, everything else real
router = APIRouter()


def limits() -> dict[str, RateLimit]:
    """Kept per app (app.state.limits), in memory."""
    return {"start": RateLimit(10, 600),          # login starts per IP
            "wrong": RateLimit(5, 3600),          # wrong codes per sender's number: guessing someone's code is hopeless
            "admin": RateLimit(10, 600)}          # admin password attempts per IP


def db(request: Request) -> Database:
    return request.app.state.db


def settings(request: Request) -> Settings:
    return request.app.state.settings


def client_ip(request: Request) -> str:
    """Behind a proxy uvicorn --proxy-headers puts the real address here; a header sent by the client itself is not trusted."""
    return request.client.host if request.client else "?"


def new_session(s: Session, user: User, st: Settings) -> str:
    t = token()
    s.add(UserSession(user_id=user.id, token_hash=digest(t), expires_at=now() + timedelta(days=st.session_days)))
    return t


def user_out(u: User) -> dict:
    return {"id": u.id, "phone": u.phone, "name": u.name, "is_demo": u.is_demo, "keep_audio": u.keep_audio, "created_at": u.created_at,
            "consent": u.consent}


def current_user(request: Request, authorization: str = Header("", include_in_schema=False)) -> User:
    if not authorization.startswith("Bearer "):
        raise Refusal(401, "unauthorized", "Нужно войти.")
    with db(request).session() as s:
        row = s.scalars(select(UserSession).where(UserSession.token_hash == digest(authorization[7:].strip()))).first()
        if row is None or row.expires_at < now():
            raise Refusal(401, "unauthorized", "Сессия закончилась, войдите снова.")
        user = row.user
        if user.blocked:
            raise Refusal(403, "blocked", "Доступ закрыт.")
        t = now()
        if t - row.last_used_at > timedelta(minutes=5):        # sliding expiry without a write on every request
            row.last_used_at, row.expires_at, user.last_seen_at = t, t + timedelta(days=settings(request).session_days), t
        s.expunge(user)
        return user


class Started(BaseModel):
    id: str
    secret: str = Field(description="keep in the app; required to collect the session")
    code: str
    number: str = Field(description="service number, digits only")
    text: str = Field(description="message the person sends")
    link: str = Field(description="https://wa.me/... opens WhatsApp with the text written")
    expires_in: int


class Polled(BaseModel):
    status: str = Field(description="pending | verified | expired | blocked | used")
    expires_in: int = 0
    token: str | None = None
    user: dict | None = None


class Demo(BaseModel):
    code: str


class Options(BaseModel):
    whatsapp: bool = Field(description="the service number is linked: WhatsApp login works right now")
    demo: bool = Field(description="login with the demo code is switched on")
    mock: bool = Field(False, description="TEMPORARY: login without WhatsApp is on (AUTH_MOCK=1)")


@router.get("/v1/auth/options", response_model=Options, tags=["auth"])
async def options(request: Request):
    """What the login screen offers. Also the app's first contact with the server: it tells the person at once if the server is out of reach."""
    st, base = settings(request), db(request)
    status = await request.app.state.bridge.status()
    with base.session() as s:
        demo_on = bool(st.demo_code) and bool(base.setting(s, "demo_login"))
    return Options(whatsapp=status.get("state") == "connected", demo=demo_on, mock=st.auth_mock)


@router.post("/v1/auth/mock", response_model=Polled, tags=["auth"])
def mock_login(request: Request):
    """TEMPORARY, for testing the app before the service WhatsApp number is linked: a session for MOCK_PHONE without any code.
    Off unless AUTH_MOCK=1. Remove together with the app's mock button before release."""
    st, base = settings(request), db(request)
    if not st.auth_mock:
        raise Refusal(404, "not_found", "Тестовый вход выключен.")
    if not request.app.state.limits["start"].hit(f"mock:{client_ip(request)}"):
        raise Refusal(429, "too_many", "Слишком много попыток входа. Подождите несколько минут.")
    with base.session() as s:
        user = s.scalars(select(User).where(User.phone == MOCK_PHONE)).first()
        if user is None:
            user = User(phone=MOCK_PHONE)
            s.add(user)
            s.flush()
        if user.blocked:
            raise Refusal(403, "blocked", "Вход с этого номера закрыт.")
        t = new_session(s, user, st)
        audit(s, MOCK_PHONE, "login", via="mock")
        return Polled(status="verified", token=t, user=user_out(user))


@router.post("/v1/auth/whatsapp", response_model=Started, tags=["auth"])
async def start(request: Request):
    st, base = settings(request), db(request)
    if not request.app.state.limits["start"].hit(client_ip(request)):
        raise Refusal(429, "too_many", "Слишком много попыток входа. Подождите несколько минут.")
    status = await request.app.state.bridge.status()
    if status.get("state") != "connected":
        raise Refusal(503, "whatsapp_unavailable", "Вход через WhatsApp временно недоступен. Попробуйте через несколько минут.")
    number = "".join(c for c in (status.get("phone") or st.wa_number) if c.isdigit())
    secret = token()
    with base.session() as s:
        s.execute(update(LoginRequest).where(LoginRequest.status == "pending", LoginRequest.expires_at < now()).values(status="expired"))
        busy = set(s.scalars(select(LoginRequest.code).where(LoginRequest.status == "pending")))
        code = login_code()
        while code in busy:
            code = login_code()
        req = LoginRequest(code=code, secret_hash=digest(secret), expires_at=now() + timedelta(seconds=st.login_ttl))
        s.add(req)
    text = t("Код входа в Tyńda: {code}", code=code)
    return Started(id=req.id, secret=secret, code=code, number=number, text=text, link=f"https://wa.me/{number}?text={quote(text)}",
                   expires_in=st.login_ttl)


@router.get("/v1/auth/whatsapp/{request_id}", response_model=Polled, tags=["auth"])
def poll(request_id: str, request: Request, x_login_secret: str = Header(...)):
    with db(request).session() as s:
        req = s.get(LoginRequest, request_id)
        if req is None or not same(req.secret_hash, digest(x_login_secret)):
            raise Refusal(404, "not_found", "Такого входа нет.")
        if req.status == "pending" and req.expires_at < now():
            req.status = "expired"
        if req.status != "verified":
            return Polled(status=req.status, expires_in=max(0, int((req.expires_at - now()).total_seconds())) if req.status == "pending" else 0)
        user = s.get(User, req.user_id)
        req.status = "used"                    # the session is handed out exactly once
        t = new_session(s, user, settings(request))
        audit(s, user.phone, "login", via="whatsapp")
        return Polled(status="verified", token=t, user=user_out(user))


@router.post("/v1/auth/demo", response_model=Polled, tags=["auth"])
def demo(body: Demo, request: Request):
    st, base = settings(request), db(request)
    with base.session() as s:
        if not st.demo_code or not base.setting(s, "demo_login"):
            raise Refusal(404, "not_found", "Демо-вход выключен.")
        if not request.app.state.limits["start"].hit(f"demo:{client_ip(request)}") or not same(body.code, st.demo_code):
            raise Refusal(401, "wrong_code", "Неверный код.")
        user = s.scalars(select(User).where(User.phone == DEMO_PHONE)).first()
        if user is None:
            user = User(phone=DEMO_PHONE, is_demo=True)        # no name: the assistant must not call a person "Демо"
            s.add(user)
            s.flush()
        elif user.name == "Демо":
            user.name = None
        t = new_session(s, user, st)
        audit(s, DEMO_PHONE, "login", via="demo")
        return Polled(status="verified", token=t, user=user_out(user))


@router.post("/v1/auth/logout", status_code=204, tags=["auth"])
def logout(request: Request, authorization: str = Header(""), user: User = Depends(current_user)):
    with db(request).session() as s:
        row = s.scalars(select(UserSession).where(UserSession.token_hash == digest(authorization[7:].strip()))).first()
        if row:
            s.delete(row)


class Incoming(BaseModel):
    phone: str
    code: str
    message_id: str | None = None


@router.post("/internal/whatsapp/incoming", include_in_schema=False)
def incoming(body: Incoming, request: Request, x_bridge_secret: str = Header("")):
    st = settings(request)
    if not st.bridge_secret or not same(x_bridge_secret, st.bridge_secret):
        raise Refusal(401, "unauthorized", "bridge secret")
    phone = normalize_phone(body.phone)
    base = db(request)
    with base.session() as s:
        reply = base.setting(s, "whatsapp_reply")
        wrong = request.app.state.limits["wrong"]
        if phone is None or wrong.blocked(phone):
            return {"result": "limited", "reply": None}
        req = s.scalars(select(LoginRequest).where(LoginRequest.code == body.code, LoginRequest.status == "pending")
                        .order_by(LoginRequest.created_at.desc())).first()
        if req is None or req.expires_at < now():
            result = "expired" if req is not None else "unknown"
            if req is not None:
                req.status = "expired"
            else:
                wrong.hit(phone)
            return {"result": result, "reply": REPLIES[result] if reply else None}
        user = s.scalars(select(User).where(User.phone == phone)).first()
        if user is None:
            user = User(phone=phone)
            s.add(user)
            s.flush()
            audit(s, phone, "signup", via="whatsapp")
        if user.blocked:
            req.status, req.phone = "blocked", phone
            return {"result": "blocked", "reply": REPLIES["blocked"] if reply else None}
        req.status, req.phone, req.user_id, req.verified_at = "verified", phone, user.id, now()
        return {"result": "verified", "reply": REPLIES["verified"] if reply else None}
