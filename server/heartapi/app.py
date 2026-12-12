"""Tyńda server.  Run: uvicorn heartapi.app:app  (settings: .env.example)

For the app (Bearer session):   /v1/auth/*, /v1/me, /v1/people, /v1/chats, /v1/results
For the bridge (shared secret): /internal/whatsapp/incoming
Admin panel:                    /admin (built React app), /admin/api/*
Bare model API (x-api-key):     POST /v1/analyses, GET /v1/info - stores nothing
Liveness:                       GET /health
Example recordings (optional):  GET /samples (SAMPLES_DIR)
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from . import admin, auth, chats, samples
from .i18n import LANG, from_header, t
from .analysis import (ADULT_FROM_YEARS, CHILD_FROM_MONTHS, LIMITED_CHILD_FROM, LIMITS, MAX_BYTES, MAX_FILES, RELIABLE_ADULT_FROM, Analyzer,
                       Refusal, parse_list)
from .assistant import Assistant
from .db import Database
from .engine import Engine
from .schemas import URGENT, Analysis, ErrorBody, Problem, Site, Symptom
from .settings import Settings, load_env_file
from .whatsapp import Bridge

log = logging.getLogger("heartapi")
BARE = {"/v1/analyses", "/v1/info"}          # the model API keeps its own key


def body(code: str, message: str) -> dict:
    return ErrorBody(error=Problem(code=code, message=message)).model_dump()


def make_claude():
    """The Anthropic client if credentials are configured (ANTHROPIC_API_KEY); otherwise the chat runs without the assistant."""
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    import anthropic
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")       # needed by keys that are not scoped to one workspace (sk-ant-usr-...)
    return anthropic.AsyncAnthropic(timeout=60.0, max_retries=2,
                                    default_headers={"anthropic-workspace-id": workspace} if workspace else None)


def create_app(models_dir: Path | str | None = None, api_key: str | None = None, settings: Settings | None = None, claude=None,
               bridge_transport=None, panel: Path | None = None) -> FastAPI:
    over = {}
    if models_dir is not None:
        over["models_dir"] = Path(models_dir)
    if api_key is not None:
        over["api_key"] = api_key or None
    cfg = settings or Settings.from_env(**over)
    if settings is not None and over:
        cfg = Settings(**{**cfg.__dict__, **over})
    panel = panel or Path(os.environ.get("ADMIN_DIST", Path(__file__).resolve().parents[2] / "admin" / "dist"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.settings = cfg
        st.limits = auth.limits()
        st.explaining = {}                      # chat id -> lock: one explanation at a time per chat
        st.engine = Engine.load(cfg.models_dir, cfg.networks)
        st.analyzer = Analyzer(st.engine)
        if cfg.database_url.startswith("sqlite"):
            cfg.data_dir.mkdir(parents=True, exist_ok=True)
        st.db = Database(cfg.database_url)
        st.db.create()
        with st.db.session() as s:
            admin.bootstrap(s, cfg.admin_login, cfg.admin_password)
        client = claude if claude is not None else make_claude()
        st.assistant = Assistant(client, cfg.claude_model, cfg.claude_effort) if client is not None else None
        st.bridge = Bridge(cfg.bridge_url, cfg.bridge_secret, transport=bridge_transport)
        log.info("models: %s; assistant: %s", st.engine.versions(), "on" if st.assistant else "off (no ANTHROPIC_API_KEY)")
        yield
        await st.bridge.close()
        st.db.engine.dispose()

    app = FastAPI(title="Tyńda API", version="1.0", lifespan=lifespan, responses={c: {"model": ErrorBody} for c in (401, 404, 413, 422, 503)})
    origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:            # the panel is served from the same origin; this is only for `npm run dev`
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(Refusal)
    async def refusal(_: Request, e: Refusal):
        return JSONResponse(status_code=e.status, content=body(e.code, t(e.message)))

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, e: RequestValidationError):
        fields = ", ".join(".".join(str(p) for p in err["loc"][1:]) for err in e.errors())
        return JSONResponse(status_code=422, content=body("bad_request", t("Неверные или пропущенные поля: {fields}", fields=fields)))

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, e: HTTPException):
        return JSONResponse(status_code=e.status_code, content=body("http_error", str(e.detail)))

    @app.middleware("http")
    async def guard(request: Request, call_next):
        LANG.set(from_header(request.headers.get("accept-language")))       # Kazakh or Russian: the app's interface language
        if cfg.api_key and request.url.path in BARE and request.headers.get("x-api-key") != cfg.api_key:
            return JSONResponse(status_code=401, content=body("unauthorized", t("Нужен ключ доступа.")))
        try:
            size = int(request.headers.get("content-length") or 0)
        except ValueError:
            return JSONResponse(status_code=400, content=body("bad_request", t("Неверный заголовок Content-Length.")))
        if size > MAX_FILES * MAX_BYTES + 2 ** 16:
            return JSONResponse(status_code=413, content=body("too_large", t("Слишком большой запрос.")))
        response = await call_next(request)
        response.headers.setdefault("x-content-type-options", "nosniff")
        response.headers.setdefault("referrer-policy", "no-referrer")
        return response

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/info")
    def info():
        e: Engine = app.state.engine
        return {"api_version": Analysis.model_fields["api_version"].default, "models": e.versions(),
                "answers": {"child": e.children is not None, "adult_rhythm": e.rhythm is not None, "adult_pump": e.pump is not None},
                "ages": {"child_from_months": CHILD_FROM_MONTHS, "adult_from_years": ADULT_FROM_YEARS,
                         "limited_child_from_years": LIMITED_CHILD_FROM, "reliable_adult_from_years": RELIABLE_ADULT_FROM},
                "limits": LIMITS, "sites": [s.value for s in Site], "symptoms": [s.value for s in Symptom],
                "urgent_symptoms": sorted(s.value for s in URGENT),
                "measured_quality": {k: v.quality for k, v in (("children", e.children), ("adult_pump", e.pump)) if v is not None}}

    @app.post("/v1/analyses", response_model=Analysis)
    async def analyse(age_months: int = Form(..., ge=0, le=1500), files: list[UploadFile] = File(...), sites: str = Form(""), symptoms: str = Form("")):
        if len(files) > MAX_FILES:
            raise Refusal(422, "file_count", t("Нужно от 1 до {n} записей.", n=MAX_FILES))
        data = [await f.read(MAX_BYTES + 1) for f in files]
        out = await app.state.analyzer.run(age_months, data, parse_list(sites, Site, "sites"), parse_list(symptoms, Symptom, "symptoms"))
        a = out.analysis
        log.info("analysis %s branch=%s files=%d usable=%d %.2fs", a.id, a.branch.value, len(files), sum(r.used for r in a.recordings), a.seconds)
        return a

    app.include_router(auth.router)
    app.include_router(chats.router)
    app.include_router(admin.router)
    samples.mount(app, Path(os.environ.get("SAMPLES_DIR") or cfg.models_dir / "samples"))
    admin.mount_panel(app, panel)
    return app


load_env_file()
app = create_app()
