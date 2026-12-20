"""Rule-based defect severity scoring and quality index calculation.

Designed behind a clean strategy function so an ML-based severity estimator
can be plugged in later without changing API routes or database tables.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ml.base import RawDetection, RawModelResult

# Configurable structural criticality weights for NEU-DET classes.
CLASS_CRITICALITY_WEIGHTS: dict[str, float] = {
    "crazing": 1.35,
    "inclusion": 1.25,
    "pitted_surface": 1.20,
    "scratches": 1.10,
    "rolled-in_scale": 1.00,
    "patches": 0.90,
}

SEVERITY_ORDER = {"none": 0, "minor": 1, "moderate": 2, "severe": 3, "unknown": -1}


@dataclass
class SeverityAssessment:
    level: str
    affected_area_pct: float | None
    quality_score: float | None
    determinable: bool
    method: str = "rule_based_v1"
    note: str | None = None


def _box_area(bbox: list[float], img_w: int, img_h: int) -> float:
    x1 = max(0.0, min(float(img_w), float(bbox[0])))
    y1 = max(0.0, min(float(img_h), float(bbox[1])))
    x2 = max(0.0, min(float(img_w), float(bbox[2])))
    y2 = max(0.0, min(float(img_h), float(bbox[3])))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def score_detection_severity(
    detection: RawDetection,
    image_size: tuple[int, int],
) -> str:
    img_w, img_h = image_size
    total_area = float(max(1, img_w * img_h))
    area_pct = (_box_area(detection.bbox, img_w, img_h) / total_area) * 100.0
    weight = CLASS_CRITICALITY_WEIGHTS.get(detection.class_name, 1.0)
    weighted = area_pct * weight
    if weighted >= 12.0:
        return "severe"
    if weighted >= 3.5:
        return "moderate"
    return "minor"


def assess_image_severity(
    model_results: list[RawModelResult],
    image_size: tuple[int, int],
) -> SeverityAssessment:
    img_w, img_h = image_size
    total_area = float(max(1, img_w * img_h))

    if img_w <= 0 or img_h <= 0:
        return SeverityAssessment(
            level="unknown",
            affected_area_pct=None,
            quality_score=None,
            determinable=False,
            note="Image dimensions unavailable; severity could not be determined.",
        )

    successful = [r for r in model_results if r.status == "success"]
    if not successful:
        return SeverityAssessment(
            level="unknown",
            affected_area_pct=None,
            quality_score=None,
            determinable=False,
            note="No model produced a successful result.",
        )

    supervised_detections: list[RawDetection] = []
    has_supervised = False
    anomaly_flagged = False
    max_anomaly_ratio = 0.0

    for res in successful:
        if res.family == "supervised_detection":
            has_supervised = True
            supervised_detections.extend(res.detections)
        elif res.family == "unsupervised_anomaly":
            if res.is_anomalous:
                anomaly_flagged = True
            if res.anomaly_score is not None and res.anomaly_threshold:
                max_anomaly_ratio = max(max_anomaly_ratio, res.anomaly_score / res.anomaly_threshold)

    if not has_supervised:
        # Unsupervised-only inspection
        if anomaly_flagged:
            level = "severe" if max_anomaly_ratio >= 1.6 else "moderate"
            score = max(15.0, round(100.0 - min(80.0, max_anomaly_ratio * 35.0), 1))
        else:
            level = "none"
            score = round(max(80.0, 100.0 - max_anomaly_ratio * 15.0), 1)
        return SeverityAssessment(
            level=level,
            affected_area_pct=None,
            quality_score=score,
            determinable=True,
            method="anomaly_rule_v1",
            note="Derived from unsupervised anomaly score (pixel area requires supervised boxes or masks).",
        )

    if not supervised_detections:
        if anomaly_flagged:
            return SeverityAssessment(
                level="moderate",
                affected_area_pct=0.0,
                quality_score=65.0,
                determinable=True,
                method="combined_rule_v1",
                note="No known defects boxed, but unsupervised anomaly model flagged an unusual pattern.",
            )
        return SeverityAssessment(
            level="none",
            affected_area_pct=0.0,
            quality_score=100.0,
            determinable=True,
            method="rule_based_v1",
        )

    # Cap total raw area at 100% in case boxes overlap heavily across models.
    total_box_area = sum(_box_area(d.bbox, img_w, img_h) for d in supervised_detections)
    area_pct = min(100.0, (total_box_area / total_area) * 100.0)
    weighted_sum = sum(
        (_box_area(d.bbox, img_w, img_h) / total_area)
        * 100.0
        * CLASS_CRITICALITY_WEIGHTS.get(d.class_name, 1.0)
        for d in supervised_detections
    )
    count_penalty = min(20.0, max(0, len(supervised_detections) - 1) * 3.5)
    anomaly_penalty = 12.0 if anomaly_flagged else 0.0

    # Severity level based on weighted defect area and count.
    if weighted_sum >= 18.0 or len(supervised_detections) >= 5:
        level = "severe"
    elif weighted_sum >= 5.0 or len(supervised_detections) >= 3 or anomaly_flagged:
        level = "moderate"
    else:
        level = "minor"

    quality_score = round(
        max(0.0, min(100.0, 100.0 - min(75.0, weighted_sum * 2.1) - count_penalty - anomaly_penalty)),
        1,
    )

    return SeverityAssessment(
        level=level,
        affected_area_pct=round(area_pct, 2),
        quality_score=quality_score,
        determinable=True,
        method="combined_rule_v1" if anomaly_flagged else "rule_based_v1",
    )
