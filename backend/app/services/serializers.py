"""ORM-to-DTO serialization helpers for SurfInspect v1 API."""

from __future__ import annotations

from app.core.config import Settings
from app.db.models import InspectionImage, InspectionRun, ModelOutput, Report
from app.schemas.common import (
    AnomalyOutputDTO,
    DetectionDTO,
    InspectionImageDTO,
    InspectionRunDetailDTO,
    InspectionRunSummaryDTO,
    ModelOutputDTO,
    ReportDTO,
    ReviewDTO,
    SeverityDTO,
    XAIOutputDTO,
)


def _file_url(settings: Settings, storage_key: str | None) -> str | None:
    if not storage_key:
        return None
    return f"{settings.api_v1_prefix}/files/{storage_key}"


def serialize_model_output(output: ModelOutput, settings: Settings) -> ModelOutputDTO:
    detections = [
        DetectionDTO(
            id=d.det_index,
            class_id=d.class_id,
            class_name=d.class_name,
            confidence=round(d.confidence, 4),
            bbox=[round(d.x1, 2), round(d.y1, 2), round(d.x2, 2), round(d.y2, 2)],
            bbox_model_space=list(d.bbox_model_space_json or []),
            low_confidence=bool(d.low_confidence),
            severity=d.severity_level,
        )
        for d in output.detections
    ]

    anomaly = None
    if output.family == "unsupervised_anomaly" or output.heatmap_key or output.anomaly_score is not None:
        anomaly = AnomalyOutputDTO(
            score=output.anomaly_score,
            threshold=output.anomaly_threshold,
            is_anomalous=output.is_anomalous,
            heatmap_url=_file_url(settings, output.heatmap_key),
            metric_name=str((output.meta_json or {}).get("metric_name", "reconstruction_error")),
        )

    return ModelOutputDTO(
        model_id=output.model_id,
        model_version=output.model_version,
        family=output.family,
        status="success" if output.status == "success" else "error",
        error=output.error_message,
        latency_ms=round(output.latency_ms or 0.0, 2),
        detections=detections,
        segmentation_mask_url=_file_url(settings, output.mask_key),
        anomaly=anomaly,
        xai=XAIOutputDTO(
            method=output.xai_method,
            status=output.xai_status if output.xai_status in ("ok", "not_available", "failed") else "not_available",
            heatmap_url=_file_url(settings, output.xai_heatmap_key),
        ),
        uncertainty=output.uncertainty_json,
        meta=dict(output.meta_json or {}),
    )


def serialize_image(image: InspectionImage, settings: Settings) -> InspectionImageDTO:
    model_results = {
        out.model_id: serialize_model_output(out, settings)
        for out in image.model_outputs
    }
    return InspectionImageDTO(
        id=image.id,
        run_id=image.run_id,
        filename=image.filename,
        image_size={"width": image.width, "height": image.height},
        original_image_url=_file_url(settings, image.storage_key) or "",
        status=image.status,
        error=image.error_message,
        processing_time_ms=round(image.processing_time_ms or 0.0, 2),
        model_results=model_results,
        severity=SeverityDTO(
            level=image.severity_level if image.severity_level in ("none", "minor", "moderate", "severe", "unknown") else "unknown",
            affected_area_pct=image.affected_area_pct,
            quality_score=image.quality_score,
            determinable=bool(image.severity_determinable),
        ),
        review=ReviewDTO(
            needs_human_review=bool(image.needs_human_review),
            reasons=list(image.review_reasons_json or []),
            review_status=image.review_status if image.review_status in ("pending", "approved", "flagged", "rejected") else "pending",
            review_note=image.review_note,
            reviewed_by=image.reviewed_by,
            reviewed_at=image.reviewed_at,
        ),
    )


def serialize_run_summary(run: InspectionRun) -> InspectionRunSummaryDTO:
    summary = run.summary_json or {}
    return InspectionRunSummaryDTO(
        id=run.id,
        mode=run.mode,
        status=run.status,
        label=run.label or f"Run {run.id[:8]}",
        selected_models=list(run.selected_models_json or []),
        total_images=run.total_images,
        processed_images=run.processed_images,
        failed_images=run.failed_images,
        defect_images=int(summary.get("defect_images", 0)),
        anomalous_images=int(summary.get("anomalous_images", 0)),
        review_flagged_images=int(summary.get("review_flagged_images", 0)),
        avg_quality_score=summary.get("avg_quality_score"),
        created_by=run.created_by,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )


def serialize_run_detail(run: InspectionRun, settings: Settings) -> InspectionRunDetailDTO:
    base = serialize_run_summary(run)
    return InspectionRunDetailDTO(
        **base.model_dump(),
        params=dict(run.params_json or {}),
        summary=dict(run.summary_json or {}),
        images=[serialize_image(img, settings) for img in run.images],
    )


def serialize_report(report: Report, settings: Settings) -> ReportDTO:
    return ReportDTO(
        id=report.id,
        run_id=report.run_id,
        image_id=report.image_id,
        format=report.format,  # type: ignore[arg-type]
        filename=report.filename,
        size_bytes=report.size_bytes,
        download_url=f"{settings.api_v1_prefix}/reports/{report.id}/download",
        created_by=report.created_by,
        created_at=report.created_at,
    )
