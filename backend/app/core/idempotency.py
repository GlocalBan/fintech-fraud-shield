import re

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from backend.app.core.errors import problem

KEY = re.compile(r"[A-Za-z0-9._-]{1,128}", re.ASCII)


class IdempotencyKeyMiddleware(BaseHTTPMiddleware):
    """Validate and forward the key. Scoring owns storage, replay and conflict checks."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method == "POST" and request.url.path.rstrip("/") == "/v1/scoring":
            keys = request.headers.getlist("idempotency-key")
            if len(keys) != 1 or KEY.fullmatch(keys[0]) is None:
                return problem(400, code="INVALID_IDEMPOTENCY_KEY", message="Supply one valid Idempotency-Key.")
            request.state.idempotency_key = keys[0]
        return await call_next(request)
