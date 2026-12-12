"""The WhatsApp bridge (bridge/, Node + Baileys) holds the linked number. The server asks it for its state and QR code and receives from it
only messages that carry a six-digit code: the phone number of the sender and the code, never other chats."""
import time

import httpx


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self, url: str, secret: str, transport: httpx.AsyncBaseTransport | None = None):
        self.url, self.secret = url, secret
        self.client = httpx.AsyncClient(base_url=url, timeout=5.0, headers={"x-bridge-secret": secret}, transport=transport)
        self._cache: tuple[float, dict] | None = None

    async def close(self) -> None:
        await self.client.aclose()

    async def status(self, fresh: bool = False) -> dict:
        """{"state": starting | qr | connected | disconnected | unreachable, "qr": str | None, "phone": "+7..." | None, ...}"""
        if not fresh and self._cache and time.monotonic() - self._cache[0] < 3:
            return self._cache[1]
        try:
            r = await self.client.get("/status")
            r.raise_for_status()
            s = r.json()
        except (httpx.HTTPError, ValueError) as e:
            s = {"state": "unreachable", "qr": None, "phone": None, "error": type(e).__name__}
        self._cache = (time.monotonic(), s)
        return s

    async def command(self, name: str) -> dict:
        """logout (unlink the number; a new QR follows) or restart (reconnect)."""
        try:
            r = await self.client.post(f"/{name}")
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise BridgeError(f"мост WhatsApp не ответил: {type(e).__name__}") from e
        self._cache = None
        return r.json()


REPLIES = {
    "verified": "Готово, номер подтверждён. Вернитесь в приложение Tyńda.",
    "expired": "Код устарел. Начните вход в приложении заново, он займёт полминуты.",
    "unknown": "Такого кода нет. Проверьте его в приложении или начните вход заново.",
    "blocked": "Вход с этого номера закрыт. Напишите в поддержку.",
    "limited": None,       # too many wrong codes from this number: silence, so guessing gives nothing
}
