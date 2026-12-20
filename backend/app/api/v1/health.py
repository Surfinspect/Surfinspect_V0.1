"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    settings = request.app.state.settings
    registry = request.app.state.registry
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "environment": settings.app_env,
        "auth_enabled": settings.auth_enabled,
        "models_total": len(registry.list_models()),
        "models_ready": registry.ready_count(),
    }


@router.get("/ready")
def ready(request: Request) -> dict:
    registry = request.app.state.registry
    return {
        "ready": registry.ready_count() > 0,
        "models_ready": registry.ready_count(),
    }
