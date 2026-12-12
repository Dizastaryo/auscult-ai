"""Storage. SQLite by default (one file in DATA_DIR), any SQLAlchemy URL works (PostgreSQL in production).

What is kept: phone number, name, family members (name, birth year and month), chats, results as codes, a thin envelope of every
recording for the result screen. The recordings themselves only if the person switched "keep recordings" on.
"""
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, TypeDecorator, create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


class UTC(TypeDecorator):
    """SQLite forgets time zones; every time here is UTC and comes back as such."""
    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=timezone.utc) if value is not None else None


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    phone: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    name: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    last_seen_at: Mapped[datetime] = mapped_column(UTC, default=now)
    blocked: Mapped[bool] = mapped_column(Boolean, default=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    keep_audio: Mapped[bool] = mapped_column(Boolean, default=False)
    consent: Mapped[str | None] = mapped_column(String(20))        # version of the terms and the consent to health data processing
    consent_at: Mapped[datetime | None] = mapped_column(UTC)

    people: Mapped[list["Person"]] = relationship(back_populates="user", cascade="all, delete-orphan", order_by="Person.created_at")
    chats: Mapped[list["Chat"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    results: Mapped[list["Result"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    sessions: Mapped[list["UserSession"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Person(Base):
    """A member of the family. Birth year and month instead of an age, so the right model is chosen also next year."""
    __tablename__ = "people"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    relation: Mapped[str] = mapped_column(String(10))           # self | child | other
    birth_year: Mapped[int] = mapped_column(Integer)
    birth_month: Mapped[int | None] = mapped_column(Integer)    # 1..12, may be unknown for adults
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)

    user: Mapped[User] = relationship(back_populates="people")


class Chat(Base):
    __tablename__ = "chats"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    person_id: Mapped[str | None] = mapped_column(ForeignKey("people.id", ondelete="SET NULL"))
    title: Mapped[str | None] = mapped_column(String(120))
    verdict: Mapped[str | None] = mapped_column(String(12))    # overall verdict of the last result: the dot in the history
    pending: Mapped[dict | None] = mapped_column(JSON)         # open request for recordings: person, symptoms
    anamnesis: Mapped[dict | None] = mapped_column(JSON)       # what the person told: symptoms, risk factors, details (report_symptoms)
    urgent_shown: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    updated_at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)

    user: Mapped[User] = relationship(back_populates="chats")
    person: Mapped[Person | None] = relationship()
    messages: Mapped[list["Message"]] = relationship(back_populates="chat", cascade="all, delete-orphan", order_by="Message.id")


class Message(Base):
    """One visible item of a chat. `llm` holds this item's exact share of the conversation with Claude (replayed unchanged, append-only);
    items the model must not see have none."""
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[str] = mapped_column(ForeignKey("chats.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(10))       # user | assistant
    kind: Mapped[str] = mapped_column(String(16))       # text | choices | record_request | recordings | analysis | urgent | notice
    text: Mapped[str | None] = mapped_column(Text)
    data: Mapped[dict | None] = mapped_column(JSON)
    llm: Mapped[list | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)

    chat: Mapped[Chat] = relationship(back_populates="messages")


class Result(Base):
    __tablename__ = "results"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    chat_id: Mapped[str | None] = mapped_column(ForeignKey("chats.id", ondelete="SET NULL"))
    person_id: Mapped[str | None] = mapped_column(ForeignKey("people.id", ondelete="SET NULL"))
    person_name: Mapped[str] = mapped_column(String(80))
    branch: Mapped[str] = mapped_column(String(8))
    verdict: Mapped[str] = mapped_column(String(12), index=True)
    analysis: Mapped[dict] = mapped_column(JSON)          # heartapi.schemas.Analysis, codes only
    envelopes: Mapped[list] = mapped_column(JSON)         # per recording: 400 points of loudness for drawing
    audio: Mapped[bool] = mapped_column(Boolean, default=False)
    seconds: Mapped[float] = mapped_column(Float)
    anamnesis: Mapped[dict | None] = mapped_column(JSON)  # complaints and risk factors at the time of the check
    plan: Mapped[dict | None] = mapped_column(JSON)       # the plan the assistant gave after this result (clinical.merge)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)

    user: Mapped[User] = relationship(back_populates="results")


class LoginRequest(Base):
    """Reverse OTP: the person sends `code` to the service number from WhatsApp; only the app that holds `secret` gets the session."""
    __tablename__ = "login_requests"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    code: Mapped[str] = mapped_column(String(6), index=True)
    secret_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(10), default="pending", index=True)     # pending | verified | used | expired | blocked
    phone: Mapped[str | None] = mapped_column(String(20))
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)
    expires_at: Mapped[datetime] = mapped_column(UTC)
    verified_at: Mapped[datetime | None] = mapped_column(UTC)


class UserSession(Base):
    __tablename__ = "user_sessions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    last_used_at: Mapped[datetime] = mapped_column(UTC, default=now)
    expires_at: Mapped[datetime] = mapped_column(UTC)

    user: Mapped[User] = relationship(back_populates="sessions")


class Admin(Base):
    __tablename__ = "admins"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    login: Mapped[str] = mapped_column("email", String(120), unique=True)      # the column kept its first name
    password_hash: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    last_login_at: Mapped[datetime | None] = mapped_column(UTC)


class AdminSession(Base):
    __tablename__ = "admin_sessions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    admin_id: Mapped[str] = mapped_column(ForeignKey("admins.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    expires_at: Mapped[datetime] = mapped_column(UTC)


class Audit(Base):
    """Who did what in the admin panel and at the door. Never message texts or results."""
    __tablename__ = "audit"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)
    actor: Mapped[str] = mapped_column(String(120))
    action: Mapped[str] = mapped_column(String(40))
    detail: Mapped[dict | None] = mapped_column(JSON)


class Setting(Base):
    __tablename__ = "settings"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[dict | list | str | int | bool | None] = mapped_column(JSON)


DEFAULTS = {"demo_login": True, "whatsapp_reply": True, "analyses_enabled": True, "assistant_enabled": True}


class Database:
    def __init__(self, url: str):
        sqlite = url.startswith("sqlite")
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if sqlite else {}, pool_pre_ping=not sqlite)
        if sqlite:
            @event.listens_for(self.engine, "connect")
            def _pragmas(conn, _):
                cur = conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA busy_timeout=5000")
                cur.close()
        self.make = sessionmaker(self.engine, expire_on_commit=False)

    def create(self) -> None:
        Base.metadata.create_all(self.engine)
        self._add_new_columns()

    def _add_new_columns(self) -> None:
        """A database made by an earlier version gets the columns added since (all nullable): no data is lost, no migration tool needed."""
        have = inspect(self.engine)
        with self.engine.begin() as con:
            for table in Base.metadata.sorted_tables:
                present = {c["name"] for c in have.get_columns(table.name)}
                for col in table.columns:
                    if col.name not in present and col.nullable:
                        con.execute(text(f'ALTER TABLE {table.name} ADD COLUMN {col.name} {col.type.compile(self.engine.dialect)}'))

    @contextmanager
    def session(self):
        s: Session = self.make()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def setting(self, s: Session, key: str):
        row = s.get(Setting, key)
        return DEFAULTS[key] if row is None else row.value

    def settings(self, s: Session) -> dict:
        return {k: self.setting(s, k) for k in DEFAULTS}


def audit(s: Session, actor: str, action: str, **detail) -> None:
    s.add(Audit(actor=actor, action=action, detail=detail or None))
