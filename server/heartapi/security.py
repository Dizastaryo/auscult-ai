"""Tokens, passwords, rate limits and small privacy helpers."""
import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque


def token() -> str:
    return secrets.token_urlsafe(32)


def digest(value: str) -> str:
    """Tokens and login secrets are stored only as SHA-256: a copy of the database opens no session."""
    return hashlib.sha256(value.encode()).hexdigest()


def same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${salt.hex()}${key.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, key = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=len(key) // 2)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got.hex(), key)


def login_code() -> str:
    return f"{secrets.randbelow(10 ** 6):06d}"


def normalize_phone(raw: str) -> str | None:
    digits = "".join(c for c in raw if c.isdigit())
    return f"+{digits}" if 8 <= len(digits) <= 15 else None


def mask_phone(phone: str | None) -> str:
    """+77011234567 -> +7 701 ••• 45 67 (shown in lists; the full number only on the person's own card)."""
    if not phone:
        return "—"
    d = phone.lstrip("+")
    if len(d) < 8:
        return "•••"
    return f"+{d[:-10] or d[0]} {d[-10:-7]} ••• {d[-4:-2]} {d[-2:]}" if len(d) >= 11 else f"+{d[:3]} ••• {d[-2:]}"


class RateLimit:
    """At most `limit` events per `window` seconds per key, in memory (one server process)."""

    def __init__(self, limit: int, window: float):
        self.limit, self.window = limit, window
        self.events: dict[str, deque] = defaultdict(deque)

    def hit(self, key: str) -> bool:
        """Counts the event; False if the key is over the limit."""
        t, q = time.monotonic(), self.events[key]
        while q and q[0] <= t - self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(t)
        return True

    def blocked(self, key: str) -> bool:
        t, q = time.monotonic(), self.events.get(key)
        return bool(q) and sum(1 for x in q if x > t - self.window) >= self.limit
