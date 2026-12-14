from fastapi import FastAPI

from backend.app.core.config import Settings
from backend.app.core.errors import install_error_handlers
from backend.app.core.idempotency import IdempotencyKeyMiddleware
from backend.app.core.observability import install_observability


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Fintech Fraud Shield", version="1.0")
    app.state.settings = settings if settings is not None else Settings()
    app.add_middleware(IdempotencyKeyMiddleware)
    install_error_handlers(app)
    install_observability(app)

    @app.get("/healthz", include_in_schema=False)
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
