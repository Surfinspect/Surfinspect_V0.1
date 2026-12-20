"""Single & batch inspection, SSE streaming, history, review sign-off, and deletion."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings, get_settings
from app.core.security import get_current_user, require_admin
from app.db.models import InspectionImage, InspectionRun, ModelOutput, User
from app.db.session import get_db
from app.schemas.common import (
    InspectionImageDTO,
    InspectionRunDetailDTO,
    InspectionRunSummaryDTO,
    ReviewUpdateRequest,
)
from app.services.orchestrator import (
    execute_batch_run,
    finalize_run_summary,
    process_single_image_sync,
)
from app.services.serializers import (
    serialize_image,
    serialize_run_detail,
    serialize_run_summary,
)
from app.services.upload_validator import UploadValidationError, validate_image_upload

router = APIRouter(tags=["inspections"])


def _parse_model_ids(raw: str) -> list[str]:
    text = (raw or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Select at least one model to run.")
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                ids = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                raise ValueError("model_ids must be a JSON array")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid model_ids JSON format.") from exc
    else:
        ids = [item.strip() for item in text.split(",") if item.strip()]
    if not ids:
        raise HTTPException(status_code=400, detail="Select at least one model to run.")
    # Deduplicate preserving order
    return list(dict.fromkeys(ids))


def _parse_params(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("params must be a JSON object")
        return data
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid params JSON format.") from exc


def _resolve_adapters(request: Request, model_ids: list[str]):
    registry = request.app.state.registry
    adapters = []
    for mid in model_ids:
        try:
            adapters.append(registry.get_ready(mid))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Model '{mid}' does not exist.") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    return adapters


def _load_run_full(db: Session, run_id: str) -> InspectionRun | None:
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


@router.post("/inspect/single", response_model=InspectionRunDetailDTO)
async def inspect_single(
    request: Request,
    file: UploadFile = File(...),
    model_ids: str = Form("demo_supervised_v1"),
    params: str = Form("{}"),
    label: str = Form(""),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    user: User | None = Depends(get_current_user),
) -> InspectionRunDetailDTO:
    selected_ids = _parse_model_ids(model_ids)
    parsed_params = _parse_params(params)
    adapters = _resolve_adapters(request, selected_ids)

    try:
        validated = await validate_image_upload(file, settings)
    except UploadValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    storage = request.app.state.storage
    storage_key = storage.save_bytes("uploads", validated.extension, validated.data)

    run = InspectionRun(
        mode="single",
        status="running",
        label=label.strip() or validated.safe_filename,
        selected_models_json=selected_ids,
        params_json=parsed_params,
        total_images=1,
        created_by=user.username if user else None,
    )
    db.add(run)
    db.flush()

    image = InspectionImage(
        run_id=run.id,
        filename=validated.safe_filename,
        storage_key=storage_key,
        mime_type=validated.mime_type,
        width=validated.width,
        height=validated.height,
        status="queued",
    )
    db.add(image)
    db.commit()
    db.refresh(image)

    await asyncio.to_thread(
        process_single_image_sync,
        db,
        image,
        adapters,
        parsed_params,
        storage,
        settings,
    )
    full_run = _load_run_full(db, run.id)
    assert full_run is not None
    finalize_run_summary(db, full_run)
    full_run = _load_run_full(db, run.id)
    assert full_run is not None
    return serialize_run_detail(full_run, settings)


@router.post("/inspect/batch", response_model=InspectionRunSummaryDTO, status_code=status.HTTP_202_ACCEPTED)
async def inspect_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    model_ids: str = Form("demo_supervised_v1"),
    params: str = Form("{}"),
    label: str = Form(""),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    user: User | None = Depends(get_current_user),
) -> InspectionRunSummaryDTO:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one image.")
    if len(files) > settings.max_batch_size:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size exceeds the maximum of {settings.max_batch_size} images.",
        )

    selected_ids = _parse_model_ids(model_ids)
    parsed_params = _parse_params(params)
    _resolve_adapters(request, selected_ids)

    storage = request.app.state.storage
    validated_uploads = []
    errors = []
    for upload in files:
        try:
            validated_uploads.append(await validate_image_upload(upload, settings))
        except UploadValidationError as exc:
            errors.append(str(exc))

    if not validated_uploads:
        raise HTTPException(status_code=400, detail="No valid images uploaded. " + " ".join(errors[:3]))

    run = InspectionRun(
        mode="batch",
        status="queued",
        label=label.strip() or f"Batch ({len(validated_uploads)} images)",
        selected_models_json=selected_ids,
        params_json={**parsed_params, **({"skipped_files": errors} if errors else {})},
        total_images=len(validated_uploads),
        created_by=user.username if user else None,
    )
    db.add(run)
    db.flush()

    for validated in validated_uploads:
        key = storage.save_bytes("uploads", validated.extension, validated.data)
        db.add(
            InspectionImage(
                run_id=run.id,
                filename=validated.safe_filename,
                storage_key=key,
                mime_type=validated.mime_type,
                width=validated.width,
                height=validated.height,
                status="queued",
            )
        )
    db.commit()
    db.refresh(run)

    task = asyncio.create_task(
        execute_batch_run(
            run_id=run.id,
            model_ids=selected_ids,
            params=parsed_params,
            registry=request.app.state.registry,
            storage=storage,
            settings=settings,
            broker=request.app.state.broker,
        )
    )
    request.app.state.bg_tasks.add(task)
    task.add_done_callback(request.app.state.bg_tasks.discard)

    return serialize_run_summary(run)


@router.get("/inspect/batch/{run_id}/stream")
async def stream_batch_events(
    run_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    run = db.get(InspectionRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Inspection run not found.")

    broker = request.app.state.broker

    async def event_generator():
        if run.status in ("completed", "partial_failed", "failed", "canceled"):
            done_payload = {
                "event": "done",
                "run_id": run.id,
                "status": run.status,
                "processed": run.processed_images,
                "failed": run.failed_images,
                "total": run.total_images,
                "summary": run.summary_json or {},
            }
            yield f"data: {json.dumps(done_payload)}\n\n"
            return

        queue = broker.subscribe(run_id)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("event") == "done":
                    break
        finally:
            broker.unsubscribe(run_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/inspect/batch/{run_id}/cancel")
def cancel_batch_run(
    run_id: str,
    request: Request,
    db: Session = Depends(get_db),
    _user: User | None = Depends(get_current_user),
) -> dict:
    run = db.get(InspectionRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Inspection run not found.")
    request.app.state.broker.cancel(run_id)
    return {"run_id": run_id, "cancel_requested": True}


@router.get("/inspections", response_model=list[InspectionRunSummaryDTO])
def list_inspections(
    status_filter: str | None = Query(default=None, alias="status"),
    model_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _user: User | None = Depends(get_current_user),
) -> list[InspectionRunSummaryDTO]:
    query = db.query(InspectionRun).order_by(InspectionRun.created_at.desc())
    if status_filter:
        query = query.filter(InspectionRun.status == status_filter)
    runs = query.offset(offset).limit(limit).all()
    if model_id:
        runs = [r for r in runs if model_id in (r.selected_models_json or [])]
    return [serialize_run_summary(r) for r in runs]


@router.get("/inspections/{run_id}", response_model=InspectionRunDetailDTO)
def get_inspection(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _user: User | None = Depends(get_current_user),
) -> InspectionRunDetailDTO:
    run = _load_run_full(db, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Inspection run not found.")
    return serialize_run_detail(run, settings)


@router.patch("/inspections/{run_id}/images/{image_id}/review", response_model=InspectionImageDTO)
def update_image_review(
    run_id: str,
    image_id: str,
    body: ReviewUpdateRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    user: User | None = Depends(get_current_user),
) -> InspectionImageDTO:
    image = (
        db.query(InspectionImage)
        .options(selectinload(InspectionImage.model_outputs).selectinload(ModelOutput.detections))
        .filter(InspectionImage.id == image_id, InspectionImage.run_id == run_id)
        .first()
    )
    if image is None:
        raise HTTPException(status_code=404, detail="Inspection image not found.")
    image.review_status = body.review_status
    image.review_note = body.review_note
    image.reviewed_by = user.username if user else "inspector"
    image.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(image)
    return serialize_image(image, settings)


@router.delete("/inspections/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_inspection(
    run_id: str,
    request: Request,
    db: Session = Depends(get_db),
    _admin: User | None = Depends(require_admin),
) -> None:
    run = _load_run_full(db, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Inspection run not found.")
    storage = request.app.state.storage
    for img in run.images:
        storage.delete(img.storage_key)
        for out in img.model_outputs:
            storage.delete(out.heatmap_key)
            storage.delete(out.mask_key)
            storage.delete(out.xai_heatmap_key)
    for rep in run.reports:
        storage.delete(rep.storage_key)
    db.delete(run)
    db.commit()
