"""Inspection orchestrator running one or more models per image and streaming progress."""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Detection, InspectionImage, InspectionRun, ModelOutput
from app.db.session import get_session_factory
from app.ml.base import BaseModelAdapter, RawModelResult
from app.ml.registry import ModelRegistry
from app.ml.severity import assess_image_severity, score_detection_severity
from app.services.serializers import serialize_image
from app.services.storage import LocalStorageBackend

logger = logging.getLogger(__name__)


class RunEventBroker:
    """In-memory progress event hub for SSE batch streaming and cooperative cancellation."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._canceled: set[str] = set()

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for past in self._history.get(run_id, []):
            queue.put_nowait(past)
        self._subscribers.setdefault(run_id, []).append(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(run_id)
        if not subs:
            return
        if queue in subs:
            subs.remove(queue)

    def publish(self, run_id: str, event: dict[str, Any]) -> None:
        hist = self._history.setdefault(run_id, [])
        hist.append(event)
        if len(hist) > 250:
            del hist[0 : len(hist) - 250]
        for queue in list(self._subscribers.get(run_id, [])):
            queue.put_nowait(event)

    def cancel(self, run_id: str) -> None:
        self._canceled.add(run_id)

    def is_canceled(self, run_id: str) -> bool:
        return run_id in self._canceled

    def clear_finished(self, run_id: str) -> None:
        self._canceled.discard(run_id)


def _run_adapter_safe(
    adapter: BaseModelAdapter,
    image_path,
    image_size: tuple[int, int],
    params: dict[str, Any],
) -> RawModelResult:
    try:
        return adapter.predict(image_path, image_size, params)
    except Exception as exc:
        logger.exception("Model '%s' failed on %s: %s", adapter.model_id, image_path, exc)
        return RawModelResult(
            model_id=adapter.model_id,
            model_version=adapter.version,
            family=adapter.family,
            status="error",
            error=f"Inference failed: {exc}",
        )


def _compute_run_summary(run: InspectionRun) -> dict[str, Any]:
    defect_images = 0
    anomalous_images = 0
    review_flagged_images = 0
    total_detections = 0
    quality_scores: list[float] = []
    class_counts: dict[str, int] = {}
    severity_counts: dict[str, int] = {}

    for image in run.images:
        if image.status != "success":
            continue
        severity_counts[image.severity_level] = severity_counts.get(image.severity_level, 0) + 1
        if image.quality_score is not None:
            quality_scores.append(image.quality_score)
        if image.needs_human_review:
            review_flagged_images += 1

        img_has_defect = False
        img_has_anomaly = False
        for out in image.model_outputs:
            if out.detections:
                img_has_defect = True
                total_detections += len(out.detections)
                for d in out.detections:
                    class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
            if out.is_anomalous:
                img_has_anomaly = True
        if img_has_defect:
            defect_images += 1
        if img_has_anomaly:
            anomalous_images += 1

    avg_quality = round(sum(quality_scores) / len(quality_scores), 1) if quality_scores else None
    return {
        "defect_images": defect_images,
        "anomalous_images": anomalous_images,
        "review_flagged_images": review_flagged_images,
        "total_detections": total_detections,
        "avg_quality_score": avg_quality,
        "class_counts": class_counts,
        "severity_counts": severity_counts,
    }


def process_single_image_sync(
    db: Session,
    image: InspectionImage,
    adapters: list[BaseModelAdapter],
    params: dict[str, Any],
    storage: LocalStorageBackend,
    settings: Settings,
) -> InspectionImage:
    t0 = time.perf_counter()
    image_path = storage.resolve_key(image.storage_key)
    image_size = (image.width, image.height)
    review_thresh = float(params.get("review_conf_thresh", settings.default_review_conf_thresh))

    # Run selected models in parallel (Branch 3a supervised + Branch 3b unsupervised).
    raw_results: list[RawModelResult] = []
    if len(adapters) == 1:
        raw_results.append(_run_adapter_safe(adapters[0], image_path, image_size, params))
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(adapters))) as pool:
            futures = [
                pool.submit(_run_adapter_safe, adapter, image_path, image_size, params)
                for adapter in adapters
            ]
            raw_results = [f.result() for f in futures]

    review_reasons: list[str] = []
    any_success = False
    first_error: str | None = None

    for raw in raw_results:
        heatmap_key = (
            storage.save_bytes("outputs", ".png", raw.heatmap_png_bytes)
            if raw.heatmap_png_bytes
            else None
        )
        mask_key = (
            storage.save_bytes("outputs", ".png", raw.mask_png_bytes)
            if raw.mask_png_bytes
            else None
        )
        xai_key = (
            storage.save_bytes("outputs", ".png", raw.xai_heatmap_png_bytes)
            if raw.xai_heatmap_png_bytes
            else None
        )

        meta = dict(raw.meta or {})
        meta.setdefault("metric_name", raw.anomaly_metric_name)

        output = ModelOutput(
            image_id=image.id,
            model_id=raw.model_id,
            model_version=raw.model_version,
            family=raw.family,
            status=raw.status,
            error_message=raw.error,
            latency_ms=raw.latency_ms,
            anomaly_score=raw.anomaly_score,
            anomaly_threshold=raw.anomaly_threshold,
            is_anomalous=raw.is_anomalous,
            heatmap_key=heatmap_key,
            mask_key=mask_key,
            xai_method=raw.xai_method,
            xai_status=raw.xai_status,
            xai_heatmap_key=xai_key,
            uncertainty_json=raw.uncertainty,
            meta_json=meta,
        )
        db.add(output)
        db.flush()

        if raw.status == "success":
            any_success = True
        else:
            first_error = first_error or raw.error
            if "model_error" not in review_reasons:
                review_reasons.append("model_error")

        if raw.is_anomalous and "anomaly_detected" not in review_reasons:
            review_reasons.append("anomaly_detected")

        for idx, det in enumerate(raw.detections):
            low_conf = det.confidence < review_thresh
            if low_conf and "low_confidence" not in review_reasons:
                review_reasons.append("low_confidence")
            db.add(
                Detection(
                    model_output_id=output.id,
                    det_index=idx,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    x1=det.bbox[0],
                    y1=det.bbox[1],
                    x2=det.bbox[2],
                    y2=det.bbox[3],
                    bbox_model_space_json=det.bbox_model_space,
                    severity_level=score_detection_severity(det, image_size),
                    low_confidence=low_conf,
                )
            )

    severity = assess_image_severity(raw_results, image_size)
    image.severity_level = severity.level
    image.severity_determinable = severity.determinable
    image.affected_area_pct = severity.affected_area_pct
    image.quality_score = severity.quality_score
    image.needs_human_review = bool(review_reasons)
    image.review_reasons_json = review_reasons
    image.status = "success" if any_success else "error"
    image.error_message = None if any_success else (first_error or "All selected models failed.")
    image.processing_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    db.commit()
    db.refresh(image)
    return image


async def execute_batch_run(
    run_id: str,
    model_ids: list[str],
    params: dict[str, Any],
    registry: ModelRegistry,
    storage: LocalStorageBackend,
    settings: Settings,
    broker: RunEventBroker,
) -> None:
    session_factory = get_session_factory()
    adapters = [registry.get_ready(mid) for mid in model_ids]

    with session_factory() as db:
        run = db.get(InspectionRun, run_id)
        if run is None:
            return
        run.status = "running"
        db.commit()
        image_ids = [img.id for img in run.images]
        total = len(image_ids)

    broker.publish(
        run_id,
        {
            "event": "init",
            "run_id": run_id,
            "total": total,
            "models": model_ids,
        },
    )

    processed = 0
    failed = 0
    canceled = False

    for index, image_id in enumerate(image_ids, start=1):
        if broker.is_canceled(run_id):
            canceled = True
            break

        with session_factory() as db:
            image = db.get(InspectionImage, image_id)
            run = db.get(InspectionRun, run_id)
            if image is None or run is None:
                continue

            await asyncio.to_thread(
                process_single_image_sync,
                db,
                image,
                adapters,
                params,
                storage,
                settings,
            )
            processed += 1
            if image.status != "success":
                failed += 1
            run.processed_images = processed
            run.failed_images = failed
            db.commit()
            dto = serialize_image(image, settings).model_dump(mode="json")

        broker.publish(
            run_id,
            {
                "event": "result",
                "run_id": run_id,
                "current": index,
                "total": total,
                "percent": round((index / max(1, total)) * 100.0, 1),
                "image": dto,
            },
        )

    with session_factory() as db:
        run = db.get(InspectionRun, run_id)
        if run is not None:
            if canceled:
                run.status = "canceled"
            elif failed == 0:
                run.status = "completed"
            elif failed < total:
                run.status = "partial_failed"
            else:
                run.status = "failed"
            run.summary_json = _compute_run_summary(run)
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
            summary = dict(run.summary_json)
            final_status = run.status
        else:
            summary = {}
            final_status = "failed"

    broker.clear_finished(run_id)
    broker.publish(
        run_id,
        {
            "event": "done",
            "run_id": run_id,
            "status": final_status,
            "processed": processed,
            "failed": failed,
            "total": total,
            "summary": summary,
        },
    )


def finalize_run_summary(db: Session, run: InspectionRun) -> None:
    run.processed_images = sum(1 for img in run.images if img.status in ("success", "error"))
    run.failed_images = sum(1 for img in run.images if img.status == "error")
    if run.total_images == 0:
        run.status = "failed"
    elif run.failed_images == 0:
        run.status = "completed"
    elif run.failed_images < run.total_images:
        run.status = "partial_failed"
    else:
        run.status = "failed"
    run.summary_json = _compute_run_summary(run)
    run.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(run)
