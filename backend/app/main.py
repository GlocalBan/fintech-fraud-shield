import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.routes import ready, router
from backend.app.core.config import Settings
from backend.app.core.errors import install_error_handlers, problem
from backend.app.core.idempotency import IdempotencyKeyMiddleware
from backend.app.core.observability import install_observability
from backend.app.db.session import Database
from backend.app.feature_store.redis_online_store import RedisOnlineStore
from backend.app.ml.serving import Registry, SchemaMismatch
from backend.app.services.model_service import active, seed
from backend.app.services.shadow_runner import ShadowRunner

logger = logging.getLogger("fraud.serving")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    settings = state.settings
    settings.validate_release()
    state.error = "DEPENDENCY_UNAVAILABLE"
    redis = db = shadow = None
    try:
        try:
            state.registry = Registry(settings.model_artifacts_dir)
            if settings.database_url is not None:
                db = state.db = Database(settings.database_url.get_secret_value(), pre_ping=False)
                timeout = settings.redis_timeout_ms / 1000
                redis = state.redis = Redis.from_url(
                    settings.redis_url.get_secret_value(), socket_timeout=timeout, socket_connect_timeout=timeout
                )
                state.store = RedisOnlineStore(redis, timeout_ms=settings.redis_timeout_ms)
                await state.store.breaker.call(state.store.preload)
                async with db.transaction() as session:
                    await seed(session, state.registry)
                shadow = state.shadow = ShadowRunner(db.sessions, state.registry, state.shadow_errors)
                state.error = None
        except SchemaMismatch:
            state.error = "SCHEMA_HASH_MISMATCH"
        except Exception as exc:  # noqa: BLE001 - keep readiness available for any model loader failure
            logger.error("startup_failed %s", type(exc).__name__)
        yield
    finally:
        if shadow:
            await shadow.close()
        if redis is not None:
            await redis.aclose()
        if db:
            await db.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Fintech Fraud Shield", version="1.0", lifespan=lifespan)
    app.state.settings = settings if settings is not None else Settings()
    app.state.error = "DEPENDENCY_UNAVAILABLE"
    app.add_middleware(IdempotencyKeyMiddleware)
    install_error_handlers(app)
    install_observability(app)

    @app.middleware("http")
    async def dependencies(request: Request, call_next):
        try:
            return await call_next(request)
        except (SQLAlchemyError, RedisError, OSError, TimeoutError) as exc:
            logger.warning("dependency_failed %s", type(exc).__name__)
            return problem(503)

    @app.get("/healthz", include_in_schema=False)
    @app.get("/readyz", include_in_schema=False)
    async def health(request: Request) -> dict[str, str]:
        state = ready(request)
        async with state.db.session() as session:
            await active(session, state.registry)
        # Redis is optional during degraded scoring. Do not reset the velocity breaker with PING.
        if state.store.breaker.state != "CLOSED":
            return {"status": "degraded"}
        return {"status": "ok"}

    app.include_router(router)
    return app
