"""Analytics summary and model-comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.services.analytics_service import compute_analytics_summary, compute_model_comparison

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary")
def analytics_summary(
    db: Session = Depends(get_db),
    _user: User | None = Depends(get_current_user),
) -> dict:
    return compute_analytics_summary(db)


@router.get("/models")
def analytics_models(
    db: Session = Depends(get_db),
    _user: User | None = Depends(get_current_user),
) -> list[dict]:
    return compute_model_comparison(db)
