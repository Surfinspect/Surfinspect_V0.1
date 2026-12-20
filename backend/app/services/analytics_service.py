"""Analytics aggregations for dashboard KPIs, distributions, and model comparisons."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sqlalchemy.orm import Session, selectinload

from app.db.models import InspectionImage, InspectionRun, ModelOutput


def compute_analytics_summary(db: Session) -> dict[str, Any]:
    runs = db.query(InspectionRun).all()
    images = (
        db.query(InspectionImage)
        .options(selectinload(InspectionImage.model_outputs).selectinload(ModelOutput.detections))
        .all()
    )

    total_runs = len(runs)
    total_images = len(images)
    defect_images = 0
    anomalous_images = 0
    review_flagged_images = 0
    total_detections = 0
    quality_scores: list[float] = []
    class_counts: Counter[str] = Counter()
    severity_counts: Counter[str] = Counter()
    daily_trend: dict[str, dict[str, int]] = defaultdict(
        lambda: {"inspected": 0, "defects": 0, "anomalies": 0}
    )

    for img in images:
        day_key = img.created_at.strftime("%Y-%m-%d") if img.created_at else "unknown"
        daily_trend[day_key]["inspected"] += 1
        severity_counts[img.severity_level] += 1
        if img.quality_score is not None:
            quality_scores.append(img.quality_score)
        if img.needs_human_review:
            review_flagged_images += 1

        has_defect = False
        has_anomaly = False
        for out in img.model_outputs:
            if out.detections:
                has_defect = True
                total_detections += len(out.detections)
                for det in out.detections:
                    class_counts[det.class_name] += 1
            if out.is_anomalous:
                has_anomaly = True
        if has_defect:
            defect_images += 1
            daily_trend[day_key]["defects"] += 1
        if has_anomaly:
            anomalous_images += 1
            daily_trend[day_key]["anomalies"] += 1

    trend_list = [
        {"date": day, **counts}
        for day, counts in sorted(daily_trend.items())[-14:]
    ]

    return {
        "total_runs": total_runs,
        "total_images": total_images,
        "defect_images": defect_images,
        "anomalous_images": anomalous_images,
        "review_flagged_images": review_flagged_images,
        "total_detections": total_detections,
        "avg_quality_score": round(sum(quality_scores) / len(quality_scores), 1)
        if quality_scores
        else None,
        "class_distribution": [
            {"class_name": k, "count": v}
            for k, v in class_counts.most_common()
        ],
        "severity_distribution": [
            {"level": level, "count": severity_counts.get(level, 0)}
            for level in ("none", "minor", "moderate", "severe", "unknown")
        ],
        "daily_trend": trend_list,
    }


def compute_model_comparison(db: Session) -> list[dict[str, Any]]:
    outputs = (
        db.query(ModelOutput)
        .options(selectinload(ModelOutput.detections))
        .all()
    )
    grouped: dict[str, list[ModelOutput]] = defaultdict(list)
    for out in outputs:
        grouped[out.model_id].append(out)

    comparison: list[dict[str, Any]] = []
    for model_id, items in sorted(grouped.items()):
        ok = [i for i in items if i.status == "success"]
        latencies = [i.latency_ms for i in ok if i.latency_ms is not None]
        det_counts = [len(i.detections) for i in ok]
        anomalies = [i for i in ok if i.is_anomalous is True]
        comparison.append(
            {
                "model_id": model_id,
                "model_version": items[-1].model_version,
                "family": items[-1].family,
                "runs": len(items),
                "success_count": len(ok),
                "error_count": len(items) - len(ok),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
                "total_detections": sum(det_counts),
                "avg_detections_per_image": round(sum(det_counts) / len(ok), 2) if ok else 0.0,
                "anomalous_count": len(anomalies),
            }
        )
    return comparison
