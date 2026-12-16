import re

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.app.core.errors import problem

KEY = re.compile(r"[A-Za-z0-9._-]{1,128}", re.ASCII)


class IdempotencyKeyMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"].rstrip("/") == "/v1/scoring":
            keys = Headers(scope=scope).getlist("idempotency-key")
            if len(keys) != 1 or KEY.fullmatch(keys[0]) is None:
                response = problem(400, code="INVALID_IDEMPOTENCY_KEY", message="Supply one valid Idempotency-Key.")
                await response(scope, receive, send)
                return
            scope.setdefault("state", {})["idempotency_key"] = keys[0]
        await self.app(scope, receive, send)
