"""W3C version 00. Never forward or log unchecked header bytes."""

import re
import secrets
from typing import TypeGuard

_FORMAT = re.compile(r"00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}")


def valid(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and _FORMAT.fullmatch(value) is not None
        and value[3:35] != "0" * 32
        and value[36:52] != "0" * 16
    )


def identifier(size: int) -> str:
    while True:
        value = secrets.token_hex(size)
        if int(value, 16):
            return value


def child(parent: str | None) -> str:
    trace, flags = (parent[3:35], parent[-2:]) if valid(parent) else (identifier(16), "00")
    return f"00-{trace}-{identifier(8)}-{flags}"


def extract(headers, key) -> str | None:
    values = [value for name, value in headers if name == key]
    if len(values) != 1 or not isinstance(values[0], bytes):
        return None
    value = values[0].decode("ascii", errors="replace")
    return value if valid(value) else None


class TraceContext:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/v1/scoring" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        trace = child(extract(scope["headers"], b"traceparent"))
        scope.setdefault("state", {})["traceparent"] = trace

        async def traced(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"traceparent", trace.encode("ascii")))
            await send(message)

        await self.app(scope, receive, traced)
