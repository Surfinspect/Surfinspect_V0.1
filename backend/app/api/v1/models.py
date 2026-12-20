"""Model registry inspection and reload endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.core.security import require_admin
from app.db.models import User
from app.schemas.common import ModelInfoDTO

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelInfoDTO])
def list_models(request: Request) -> list[ModelInfoDTO]:
    return request.app.state.registry.list_models()


@router.get("/{model_id}", response_model=ModelInfoDTO)
def get_model(model_id: str, request: Request) -> ModelInfoDTO:
    adapter = request.app.state.registry.get(model_id)
    if adapter is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found.",
        )
    return adapter.info()


@router.post("/{model_id}/reload", response_model=ModelInfoDTO)
def reload_model(
    model_id: str,
    request: Request,
    _admin: User | None = Depends(require_admin),
) -> ModelInfoDTO:
    try:
        return request.app.state.registry.reload_model(model_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found.",
        ) from exc
