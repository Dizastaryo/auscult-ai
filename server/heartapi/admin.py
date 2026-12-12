"""Admin panel API (/admin/api) and the built panel itself (/admin). The panel never shows chat texts: only accounts, results as codes,
the WhatsApp number's state and the service's settings."""
from collections import Counter
from datetime import timedelta
from pathlib import Path

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from .analysis import Refusal
from .auth import client_ip, db, settings
from .db import DEFAULTS, Admin, AdminSession, Audit, Chat, LoginRequest, Person, Result, Setting, User, UserSession, audit, now
from .people import public
from .security import check_password, digest, hash_password, mask_phone, token
from .whatsapp import BridgeError

router = APIRouter(prefix="/admin/api", tags=["admin"])
VERDICTS = ("no_signs", "unclear", "signs", "urgent")


def bootstrap(s: Session, login: str | None, password: str | None) -> None:
    """The administrator is the one in ADMIN_LOGIN / ADMIN_PASSWORD. A new password closes the old sessions; a new login replaces the
    old administrator, so an account that is no longer in the settings cannot sign in."""
    if not login or not password:
        return
    for old in s.scalars(select(Admin).where(Admin.login != login)):
        s.execute(AdminSession.__table__.delete().where(AdminSession.admin_id == old.id))
        s.delete(old)
        audit(s, old.login, "admin_removed")
    a = s.scalars(select(Admin).where(Admin.login == login)).first()
    if a is None:
        s.add(Admin(login=login, password_hash=hash_password(password)))
        audit(s, login, "admin_created")
    elif not check_password(password, a.password_hash):
        a.password_hash = hash_password(password)
        s.execute(AdminSession.__table__.delete().where(AdminSession.admin_id == a.id))
        audit(s, login, "admin_password_changed")


def current_admin(request: Request, authorization: str = Header("", include_in_schema=False)) -> str:
    if not authorization.startswith("Bearer "):
        raise Refusal(401, "unauthorized", "Нужно войти.")
    with db(request).session() as s:
        row = s.scalars(select(AdminSession).where(AdminSession.token_hash == digest(authorization[7:].strip()))).first()
        if row is None or row.expires_at < now():
            raise Refusal(401, "unauthorized", "Сессия закончилась, войдите снова.")
        return s.get(Admin, row.admin_id).login


class Login(BaseModel):
    login: str
    password: str


@router.post("/login")
def login(body: Login, request: Request):
    if not request.app.state.limits["admin"].hit(client_ip(request)):
        raise Refusal(429, "too_many", "Слишком много попыток. Подождите 10 минут.")
    with db(request).session() as s:
        name = body.login.strip().lower()
        a = s.scalars(select(Admin).where(Admin.login == name)).first()
        if a is None or not check_password(body.password, a.password_hash):
            audit(s, name[:120], "admin_login_failed", ip=client_ip(request))
            raise Refusal(401, "wrong_password", "Неверный логин или пароль.")
        t = token()
        s.add(AdminSession(admin_id=a.id, token_hash=digest(t), expires_at=now() + timedelta(hours=settings(request).admin_session_hours)))
        a.last_login_at = now()
        audit(s, a.login, "admin_login", ip=client_ip(request))
        return {"token": t, "login": a.login}


@router.post("/logout", status_code=204)
def logout(request: Request, authorization: str = Header(""), who: str = Depends(current_admin)):
    with db(request).session() as s:
        s.execute(AdminSession.__table__.delete().where(AdminSession.token_hash == digest(authorization[7:].strip())))


@router.get("/me")
def me(who: str = Depends(current_admin)):
    return {"login": who}


# ---------- overview

@router.get("/overview")
async def overview(request: Request, days: int = 14, who: str = Depends(current_admin)):
    days = max(7, min(days, 90))
    t = now()
    since = t - timedelta(days=days)
    st = request.app.state
    with db(request).session() as s:
        users = s.scalar(select(func.count()).select_from(User).where(User.is_demo.is_(False))) or 0
        new7 = s.scalar(select(func.count()).select_from(User).where(User.created_at >= t - timedelta(days=7), User.is_demo.is_(False))) or 0
        active7 = s.scalar(select(func.count()).select_from(User).where(User.last_seen_at >= t - timedelta(days=7), User.is_demo.is_(False))) or 0
        total = s.scalar(select(func.count()).select_from(Result)) or 0
        rows = s.execute(select(Result.created_at, Result.verdict, Result.branch, Result.seconds).where(Result.created_at >= since)).all()
        logins = Counter(s.scalars(select(LoginRequest.status).where(LoginRequest.created_at >= t - timedelta(days=7))))
    by_day = {(since + timedelta(days=i + 1)).date().isoformat(): Counter() for i in range(days)}
    for at, verdict, _, _ in rows:
        key = at.date().isoformat()
        if key in by_day:
            by_day[key][verdict] += 1
    secs = sorted(r.seconds for r in rows)
    bridge = await st.bridge.status()
    started = sum(logins.values())
    return {
        "users": {"total": users, "new_7d": new7, "active_7d": active7},
        "results": {"total": total, "period": len(rows), "verdicts": {v: sum(1 for r in rows if r.verdict == v) for v in VERDICTS},
                    "branches": {b: sum(1 for r in rows if r.branch == b) for b in ("child", "adult")},
                    "seconds_median": secs[len(secs) // 2] if secs else None,
                    "seconds_p90": secs[int(len(secs) * 0.9)] if secs else None},
        "series": [{"day": d, **{v: c[v] for v in VERDICTS}} for d, c in by_day.items()],
        "logins_7d": {"started": started, "verified": logins["used"] + logins["verified"], "expired": logins["expired"], "blocked": logins["blocked"]},
        "whatsapp": {"state": bridge.get("state"), "phone": bridge.get("phone")},
        "models": st.engine.versions(), "queue": st.analyzer.busy, "assistant": st.assistant is not None,
    }


# ---------- WhatsApp

@router.get("/whatsapp")
async def whatsapp(request: Request, who: str = Depends(current_admin)):
    status = await request.app.state.bridge.status(fresh=True)
    with db(request).session() as s:
        recent = s.scalars(select(LoginRequest).order_by(LoginRequest.created_at.desc()).limit(20)).all()
        reply = db(request).setting(s, "whatsapp_reply")
        return {"bridge": status, "reply": reply, "fallback_number": settings(request).wa_number or None,
                "recent": [{"at": r.created_at, "status": "expired" if r.status == "pending" and r.expires_at < now() else r.status,
                            "phone": mask_phone(r.phone)} for r in recent]}


@router.post("/whatsapp/{command}")
async def whatsapp_command(command: str, request: Request, who: str = Depends(current_admin)):
    if command not in ("logout", "restart"):
        raise Refusal(404, "not_found", "Нет такой команды.")
    try:
        r = await request.app.state.bridge.command(command)
    except BridgeError as e:
        raise Refusal(502, "bridge_unreachable", str(e)) from e
    with db(request).session() as s:
        audit(s, who, f"whatsapp_{command}")
    return r


# ---------- users

def user_row(u: User, results: int, people: int) -> dict:
    return {"id": u.id, "phone": mask_phone(u.phone), "name": u.name, "created_at": u.created_at, "last_seen_at": u.last_seen_at,
            "blocked": u.blocked, "is_demo": u.is_demo, "results": results, "people": people}


@router.get("/users")
def users(request: Request, q: str = "", page: int = 1, size: int = 25, who: str = Depends(current_admin)):
    size, page = max(5, min(size, 100)), max(1, page)
    with db(request).session() as s:
        n_res = select(func.count()).select_from(Result).where(Result.user_id == User.id).scalar_subquery()
        n_ppl = select(func.count()).select_from(Person).where(Person.user_id == User.id).scalar_subquery()
        stmt = select(User, n_res, n_ppl)
        count = select(func.count()).select_from(User)
        if q.strip():
            like = f"%{q.strip()}%"
            digits = "".join(c for c in q if c.isdigit())
            cond = or_(User.name.ilike(like), *([User.phone.like(f"%{digits}%")] if digits else []))
            stmt, count = stmt.where(cond), count.where(cond)
        total = s.scalar(count) or 0
        rows = s.execute(stmt.order_by(User.created_at.desc()).offset((page - 1) * size).limit(size)).all()
        return {"total": total, "page": page, "size": size, "items": [user_row(u, r, p) for u, r, p in rows]}


def get_user(s: Session, user_id: str) -> User:
    u = s.get(User, user_id)
    if u is None:
        raise Refusal(404, "not_found", "Нет такого пользователя.")
    return u


@router.get("/users/{user_id}")
def user(user_id: str, request: Request, who: str = Depends(current_admin)):
    with db(request).session() as s:
        u = get_user(s, user_id)
        sessions = s.scalar(select(func.count()).select_from(UserSession).where(UserSession.user_id == u.id, UserSession.expires_at > now())) or 0
        chats = s.scalar(select(func.count()).select_from(Chat).where(Chat.user_id == u.id)) or 0
        res = s.scalars(select(Result).where(Result.user_id == u.id).order_by(Result.created_at.desc()).limit(50)).all()
        audit(s, who, "user_viewed", user=u.id)
        return {**user_row(u, len(res), len(u.people)), "phone_full": u.phone, "keep_audio": u.keep_audio, "sessions": sessions, "chats": chats,
                "people": [public(p) for p in u.people],
                "results": [{"id": r.id, "created_at": r.created_at, "person": r.person_name, "branch": r.branch, "verdict": r.verdict,
                             "seconds": r.seconds} for r in res]}


class Block(BaseModel):
    blocked: bool


@router.post("/users/{user_id}/block")
def block(user_id: str, body: Block, request: Request, who: str = Depends(current_admin)):
    with db(request).session() as s:
        u = get_user(s, user_id)
        u.blocked = body.blocked
        if body.blocked:
            s.execute(UserSession.__table__.delete().where(UserSession.user_id == u.id))
        audit(s, who, "user_blocked" if body.blocked else "user_unblocked", user=u.id)
        return {"blocked": u.blocked}


@router.post("/users/{user_id}/sessions/revoke")
def revoke(user_id: str, request: Request, who: str = Depends(current_admin)):
    with db(request).session() as s:
        u = get_user(s, user_id)
        n = s.execute(UserSession.__table__.delete().where(UserSession.user_id == u.id)).rowcount
        audit(s, who, "sessions_revoked", user=u.id, count=n)
        return {"revoked": n}


@router.delete("/users/{user_id}", status_code=204)
def delete_user(user_id: str, request: Request, who: str = Depends(current_admin)):
    import shutil
    with db(request).session() as s:
        u = get_user(s, user_id)
        for r in u.results:
            shutil.rmtree(settings(request).data_dir / "audio" / r.id, ignore_errors=True)
        s.delete(u)
        audit(s, who, "user_deleted", user=user_id)


# ---------- results

@router.get("/results")
def results(request: Request, verdict: str = "", branch: str = "", page: int = 1, size: int = 25, who: str = Depends(current_admin)):
    size, page = max(5, min(size, 100)), max(1, page)
    with db(request).session() as s:
        stmt, count = select(Result), select(func.count()).select_from(Result)
        if verdict:
            stmt, count = stmt.where(Result.verdict == verdict), count.where(Result.verdict == verdict)
        if branch:
            stmt, count = stmt.where(Result.branch == branch), count.where(Result.branch == branch)
        total = s.scalar(count) or 0
        rows = s.scalars(stmt.order_by(Result.created_at.desc()).offset((page - 1) * size).limit(size)).all()
        return {"total": total, "page": page, "size": size, "items": [{
            "id": r.id, "created_at": r.created_at, "user_id": r.user_id, "branch": r.branch, "verdict": r.verdict, "seconds": r.seconds,
            "age_years": r.analysis.get("age_years"), "reliability": r.analysis.get("reliability"), "models": r.analysis.get("models"),
            "recordings": len(r.analysis.get("recordings", [])), "used": sum(1 for x in r.analysis.get("recordings", []) if x.get("used"))}
            for r in rows]}


@router.get("/results/{result_id}")
def result(result_id: str, request: Request, who: str = Depends(current_admin)):
    with db(request).session() as s:
        r = s.get(Result, result_id)
        if r is None:
            raise Refusal(404, "not_found", "Нет такого результата.")
        return {"id": r.id, "created_at": r.created_at, "user_id": r.user_id, "verdict": r.verdict, "analysis": r.analysis, "envelopes": r.envelopes}


# ---------- settings, audit, system

@router.get("/settings")
def get_settings(request: Request, who: str = Depends(current_admin)):
    with db(request).session() as s:
        return {**db(request).settings(s), "demo_code_set": bool(settings(request).demo_code)}


@router.put("/settings")
def put_settings(body: dict, request: Request, who: str = Depends(current_admin)):
    unknown = set(body) - set(DEFAULTS)
    if unknown or any(not isinstance(v, bool) for v in body.values()):
        raise Refusal(422, "bad_value", f"Неизвестные или неверные настройки: {sorted(unknown) or 'нужны true/false'}")
    with db(request).session() as s:
        for k, v in body.items():
            row = s.get(Setting, k)
            if row is None:
                s.add(Setting(key=k, value=v))
            else:
                row.value = v
        audit(s, who, "settings_changed", **body)
        s.flush()
        return db(request).settings(s)


@router.get("/audit")
def audit_log(request: Request, page: int = 1, size: int = 50, who: str = Depends(current_admin)):
    size, page = max(10, min(size, 200)), max(1, page)
    with db(request).session() as s:
        total = s.scalar(select(func.count()).select_from(Audit)) or 0
        rows = s.scalars(select(Audit).order_by(Audit.at.desc(), Audit.id.desc()).offset((page - 1) * size).limit(size)).all()
        return {"total": total, "page": page, "size": size,
                "items": [{"id": a.id, "at": a.at, "actor": mask_phone(a.actor) if a.actor.startswith("+") else a.actor, "action": a.action,
                           "detail": a.detail} for a in rows]}


@router.get("/system")
async def system(request: Request, who: str = Depends(current_admin)):
    st, cfg = request.app.state, settings(request)
    e = st.engine
    return {"models": e.versions(), "quality": {k: v.quality for k, v in (("children", e.children), ("adult_pump", e.pump)) if v is not None},
            "answers": {"child": e.children is not None, "adult_rhythm": e.rhythm is not None, "adult_pump": e.pump is not None},
            "queue": st.analyzer.busy, "assistant": {"enabled": st.assistant is not None, "model": cfg.claude_model, "effort": cfg.claude_effort},
            "whatsapp": await st.bridge.status(), "demo_code_set": bool(cfg.demo_code), "bridge_secret_set": bool(cfg.bridge_secret),
            "database": cfg.database_url.split(":", 1)[0]}


# ---------- the built panel

def mount_panel(app, folder: Path) -> None:
    """Serves admin/dist (npm run build) at /admin; any unknown path gives index.html so the panel's own routes work after a reload."""
    index = folder / "index.html"

    @app.get("/admin", include_in_schema=False)
    @app.get("/admin/{path:path}", include_in_schema=False)
    def panel(path: str = ""):
        if path.startswith("api/"):
            raise Refusal(404, "not_found", "Нет такого адреса.")
        f = (folder / path).resolve()
        if path and f.is_file() and folder.resolve() in f.parents:
            return FileResponse(f)
        if index.exists():
            return FileResponse(index, headers={"cache-control": "no-cache"})
        return HTMLResponse("<p>Панель не собрана: cd admin && npm run build</p>", status_code=503)
