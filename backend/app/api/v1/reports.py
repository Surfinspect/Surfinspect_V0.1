"""Report generation, listing, and download endpoints (PDF, CSV, JSON)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings, get_settings
from app.core.security import get_current_user
from app.db.models import InspectionImage, InspectionRun, ModelOutput, Report, User
from app.db.session import get_db
from app.schemas.common import ReportDTO
from app.services.report_service import (
    generate_csv_report,
    generate_json_report,
    generate_pdf_report,
)
from app.services.serializers import serialize_report

router = APIRouter(tags=["reports"])

MEDIA_TYPES = {
    "pdf": "application/pdf",
    "csv": "text/csv; charset=utf-8",
    "json": "application/json; charset=utf-8",
}


def _load_run(db: Session, run_id: str) -> InspectionRun | None:
    return (
        db.query(InspectionRun)
        .options(
            selectinload(InspectionRun.images)
            .selectinload(InspectionImage.model_outputs)
            .selectinload(ModelOutput.detections)
        )
        .filter(InspectionRun.id == run_id)
        .first()
    )


@router.get("/reports", response_model=list[ReportDTO])
def list_reports(
    run_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _user: User | None = Depends(get_current_user),
) -> list[ReportDTO]:
    query = db.query(Report).order_by(Report.created_at.desc())
    if run_id:
        query = query.filter(Report.run_id == run_id)
    return [serialize_report(r, settings) for r in query.limit(limit).all()]


@router.post("/inspections/{run_id}/reports", response_model=ReportDTO)
def create_report(
    run_id: str,
    request: Request,
    fmt: Literal["pdf", "csv", "json"] = Query(default="pdf", alias="format"),
    image_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    user: User | None = Depends(get_current_user),
) -> ReportDTO:
    run = _load_run(db, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Inspection run not found.")

    images = list(run.images)
    if image_id:
        images = [img for img in images if img.id == image_id]
        if not images:
            raise HTTPException(status_code=404, detail="Image not found in this run.")

    storage = request.app.state.storage
    try:
        if fmt == "pdf":
            data, filename = generate_pdf_report(run, images, storage)
        elif fmt == "csv":
            data, filename = generate_csv_report(run, images)
        else:
            data, filename = generate_json_report(run, images, settings)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Report generation failed: {exc}") from exc

    key = storage.save_bytes("reports", f".{fmt}", data)
    report = Report(
        run_id=run.id,
        image_id=image_id,
        format=fmt,
        filename=filename,
        storage_key=key,
        size_bytes=len(data),
        created_by=user.username if user else None,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return serialize_report(report, settings)


@router.get("/reports/{report_id}/download")
def download_report(
    report_id: str,
    request: Request,
    db: Session = Depends(get_db),
    _user: User | None = Depends(get_current_user),
):
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    path = request.app.state.storage.resolve_key(report.storage_key)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report file missing from storage.")
    return FileResponse(
        path=str(path),
        media_type=MEDIA_TYPES.get(report.format, "application/octet-stream"),
        filename=report.filename,
    )
