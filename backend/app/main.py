import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.routes import ready, router
from backend.app.core.admission_control import Admission, Gradient2
from backend.app.core.config import Settings
from backend.app.core.errors import install_error_handlers, problem
from backend.app.core.idempotency import IdempotencyKeyMiddleware
from backend.app.core.observability import install_observability
from backend.app.core.trace_context import TraceContext
from backend.app.db.session import Database
from backend.app.feature_store.redis_online_store import RedisOnlineStore, VelocityIO
from backend.app.ml.serving import SchemaMismatch, load_registry
from backend.app.services.config_cache import ConfigCache
from backend.app.services.model_service import active, sync_active_bundle_registry
from backend.app.services.projection_batcher import AsyncProjectionBatcher
from backend.app.services.shadow_runner import ShadowRunner

logger = logging.getLogger("fraud.serving")


class DurabilityError(RuntimeError):
    """An unsafe PostgreSQL session cannot enter release service."""


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    settings = state.settings
    settings.validate_release()
    state.error = "DEPENDENCY_UNAVAILABLE"
    redis = db = shadow = io = batcher = None
    try:
        try:
            state.registry = load_registry(settings.model_artifacts_dir)
            if settings.database_url is not None:
                db = state.db = Database(
                    settings.database_url.get_secret_value(),
                    pre_ping=False,
                    pool_size=settings.db_pool_size,
                    max_overflow=settings.db_max_overflow,
                )
                async with db.session() as session:
                    durability = await session.scalar(text("SHOW synchronous_commit"))
                logging.getLogger("fraud.http").info("postgres synchronous_commit=%s", durability)
                if settings.require_admin_token and durability == "off":
                    raise DurabilityError("Release requires PostgreSQL synchronous_commit, got off")
                io = VelocityIO()
                redis = state.redis = Redis.from_url(
                    settings.redis_url.get_secret_value(),
                    socket_timeout=settings.redis_op_timeout_ms / 1000,
                    socket_connect_timeout=settings.redis_connect_timeout_ms / 1000,
                    max_connections=settings.redis_max_connections,
                )
                state.store = RedisOnlineStore(
                    redis,
                    timeout_ms=settings.redis_op_timeout_ms,
                    failure_threshold=settings.failure_threshold,
                    recovery_timeout_sec=settings.recovery_timeout_sec,
                    io=io,
                    queue=(settings.queue_target_review_rate, settings.queue_lambda_step, settings.queue_lambda_max)
                    if settings.queue_controller_enabled
                    else None,
                )
                await io.run(state.store.breaker.call(state.store.preload))
                await io.run(
                    state.store.warm_pool(
                        min(settings.redis_max_connections, settings.db_pool_size + settings.db_max_overflow)
                    )
                )
                async with db.transaction() as session:
                    await sync_active_bundle_registry(session, state.registry)
                state.config = ConfigCache(db, state.registry, state.store)
                shadow = state.shadow = ShadowRunner(
                    db.sessions, state.registry, state.shadow_errors, state.scoring_metrics
                )
                batcher = state.projection_batcher = AsyncProjectionBatcher(db, state.scoring_metrics, state.store)
                batcher.start()
                state.error = None
        except DurabilityError:
            raise
        except SchemaMismatch:
            state.error = "SCHEMA_HASH_MISMATCH"
        except Exception as exc:  # noqa: BLE001 - keep readiness available for any model loader failure
            logger.error("startup_failed %s", type(exc).__name__)
        yield
    finally:
        if batcher:
            await batcher.stop_and_flush()
        state.scoring_metrics.close()
        if shadow:
            await shadow.close()
        if io is not None:
            try:
                if redis is not None:
                    await io.run(redis.aclose())
            finally:
                await io.close()
        if db:
            await db.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Fintech Fraud Shield", version="1.1.0", lifespan=lifespan)
    app.state.settings = settings if settings is not None else Settings()
    app.state.error = "DEPENDENCY_UNAVAILABLE"
    app.add_middleware(IdempotencyKeyMiddleware)
    cfg = app.state.settings
    app.state.admission = Gradient2(cfg.admission_min, cfg.admission_initial, cfg.admission_max)
    app.add_middleware(Admission, state=app.state)
    app.add_middleware(TraceContext)
    install_error_handlers(app)
    install_observability(app)

    async def unavailable(request: Request, exc: Exception):
        logger.warning("dependency_failed %s", type(exc).__name__)
        return problem(503)

    for dependency in (SQLAlchemyError, RedisError, OSError, TimeoutError):
        app.add_exception_handler(dependency, unavailable)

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
