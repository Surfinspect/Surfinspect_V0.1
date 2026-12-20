"""FastAPI application factory for SurfInspect V0.1."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import analytics, auth, files, health, inspections, models, reports
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.core.security import hash_password
from app.db.models import User
from app.db.session import create_tables, get_session_factory, init_db_engine
from app.ml.registry import ModelRegistry
from app.services.orchestrator import RunEventBroker
from app.services.storage import LocalStorageBackend

logger = logging.getLogger(__name__)


def _check_auth_config(settings: Settings) -> None:
    if settings.auth_enabled and settings.jwt_secret_key == "change-this-secret-in-production":
        if settings.app_env.lower() == "production":
            raise RuntimeError(
                "Refusing to start in production with the default JWT_SECRET_KEY. "
                "Set a strong secret in backend/.env."
            )
        logger.warning(
            "AUTH_ENABLED=true with default JWT_SECRET_KEY. Replace it in backend/.env before deployment."
        )


def _seed_default_admin(settings: Settings) -> None:
    if not settings.auth_enabled:
        return
    factory = get_session_factory()
    with factory() as db:
        existing = db.query(User).filter(User.username == settings.default_admin_username).first()
        if existing is None:
            db.add(
                User(
                    username=settings.default_admin_username,
                    full_name="System Administrator",
                    password_hash=hash_password(settings.default_admin_password),
                    role="admin",
                    is_active=True,
                )
            )
            db.commit()
            logger.info("Seeded default admin user '%s'.", settings.default_admin_username)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    configure_logging()
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _check_auth_config(settings)
        init_db_engine(settings.database_url)
        create_tables()
        _seed_default_admin(settings)

        storage = LocalStorageBackend(settings.storage_path)
        registry = ModelRegistry(settings.registry_path)
        registry.load_all()

        app.state.settings = settings
        app.state.storage = storage
        app.state.registry = registry
        app.state.broker = RunEventBroker()
        app.state.bg_tasks = set()

        logger.info(
            "SurfInspect API started (%d/%d models ready).",
            registry.ready_count(),
            len(registry.list_models()),
        )
        yield
        for task in list(app.state.bg_tasks):
            task.cancel()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Modular FastAPI backend for SurfInspect industrial surface defect "
            "detection, unsupervised anomaly detection, analytics, and reporting."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    if settings_override is not None:
        app.dependency_overrides[get_settings] = lambda: settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def safe_exception_handler(_request: Request, exc: Exception):
        request_id = uuid.uuid4().hex[:10]
        logger.exception("Unhandled server error [%s]: %s", request_id, exc)
        return JSONResponse(
            status_code=500,
            content={
                "code": "internal_error",
                "message": "An unexpected error occurred while processing the request.",
                "request_id": request_id,
            },
        )

    prefix = settings.api_v1_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(auth.router, prefix=prefix)
    app.include_router(models.router, prefix=prefix)
    app.include_router(inspections.router, prefix=prefix)
    app.include_router(analytics.router, prefix=prefix)
    app.include_router(reports.router, prefix=prefix)
    app.include_router(files.router, prefix=prefix)

    @app.get("/")
    def root() -> dict:
        return {
            "service": settings.app_name,
            "version": "0.1.0",
            "docs": "/docs",
            "api_prefix": prefix,
        }

    return app


app = create_app()
