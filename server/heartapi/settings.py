"""All settings come from the environment (see .env.example). Nothing secret has a default."""
import os
from dataclasses import dataclass
from pathlib import Path


def load_env_file(path: Path | None = None) -> Path | None:
    """KEY=VALUE lines of .env (the working folder, else the repository root) into the environment, without overriding what is already set.
    docker compose passes .env itself; this is for running the server directly. AUSCULT_NO_ENV_FILE=1 turns it off (tests)."""
    if os.environ.get("AUSCULT_NO_ENV_FILE"):
        return None
    candidates = [path] if path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for f in candidates:
        if f and f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                value = value.strip().strip('"').strip("'")
                if value:
                    os.environ.setdefault(key.strip(), value)
            return f
    return None


def _flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None or v == "" else v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    data_dir: Path                     # database file and kept recordings
    database_url: str
    api_key: str | None                # x-api-key for the bare model API (/v1/analyses, /v1/info)
    networks: int | None               # children fold networks to use; None = all
    bridge_url: str                    # WhatsApp bridge, internal network only
    bridge_secret: str                 # shared by the server and the bridge
    wa_number: str                     # service number, used when the bridge does not know it yet
    claude_model: str
    claude_effort: str
    admin_login: str | None            # the admin panel: a login and a password
    admin_password: str | None
    demo_code: str | None              # login without WhatsApp for the thesis defence; off when empty
    auth_mock: bool = False            # TEMPORARY: login without WhatsApp as MOCK_PHONE (AUTH_MOCK=1); remove before release
    login_ttl: int = 120               # seconds a login code lives
    session_days: int = 90
    admin_session_hours: int = 12

    @classmethod
    def from_env(cls, **override) -> "Settings":
        data = Path(os.environ.get("DATA_DIR", "data"))
        values = dict(
            models_dir=Path(os.environ.get("MODELS_DIR", "models")),
            data_dir=data,
            database_url=os.environ.get("DATABASE_URL") or f"sqlite:///{(data / 'auscult.db').as_posix()}",
            api_key=os.environ.get("HEARTAPI_KEY") or None,
            networks=int(os.environ["HEARTAPI_NETWORKS"]) if os.environ.get("HEARTAPI_NETWORKS") else None,
            bridge_url=os.environ.get("BRIDGE_URL", "http://127.0.0.1:8090").rstrip("/"),
            bridge_secret=os.environ.get("BRIDGE_SECRET", ""),
            wa_number="".join(c for c in os.environ.get("WA_NUMBER", "") if c.isdigit()),
            claude_model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
            claude_effort=os.environ.get("CLAUDE_EFFORT", "high"),
            admin_login=(os.environ.get("ADMIN_LOGIN") or os.environ.get("ADMIN_EMAIL") or "").strip().lower() or None,
            admin_password=os.environ.get("ADMIN_PASSWORD") or None,
            demo_code=os.environ.get("DEMO_CODE") or None,
            auth_mock=_flag("AUTH_MOCK", False),
        )
        values.update(override)
        return cls(**values)
