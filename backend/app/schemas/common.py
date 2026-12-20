"""Shared Pydantic v2 schemas for the SurfInspect v1 API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DECISION_SUPPORT_DISCLAIMER = (
    "Model-generated predictions are for decision support only and must be reviewed "
    "by a qualified human inspector before any manufacturing decision."
)


class ModelCapabilities(BaseModel):
    bounding_boxes: bool = False
    segmentation_mask: bool = False
    anomaly_score: bool = False
    anomaly_heatmap: bool = False
    gradcam: bool = False
    uncertainty: bool = False


class ParamFieldSchema(BaseModel):
    type: Literal["float", "int", "bool", "select"]
    label: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[str] | None = None
    description: str = ""


class ModelInfoDTO(BaseModel):
    model_id: str
    display_name: str
    family: str
    version: str
    status: Literal["ready", "unavailable"]
    unavailable_reason: str | None = None
    device: str = "cpu"
    dataset: str = ""
    trained_from_scratch: bool | None = None
    description: str = ""
    caveat: str | None = None
    classes: list[str] = Field(default_factory=list)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    params_schema: dict[str, ParamFieldSchema] = Field(default_factory=dict)


class DetectionDTO(BaseModel):
    id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]
    bbox_model_space: list[float] = Field(default_factory=list)
    low_confidence: bool = False
    severity: str = "minor"


class AnomalyOutputDTO(BaseModel):
    score: float | None = None
    threshold: float | None = None
    is_anomalous: bool | None = None
    heatmap_url: str | None = None
    metric_name: str = "reconstruction_error"


class XAIOutputDTO(BaseModel):
    method: str | None = None
    status: Literal["ok", "not_available", "failed"] = "not_available"
    heatmap_url: str | None = None
    note: str | None = None


class ModelOutputDTO(BaseModel):
    model_id: str
    model_version: str
    family: str
    status: Literal["success", "error"]
    error: str | None = None
    latency_ms: float = 0.0
    detections: list[DetectionDTO] = Field(default_factory=list)
    segmentation_mask_url: str | None = None
    anomaly: AnomalyOutputDTO | None = None
    xai: XAIOutputDTO = Field(default_factory=XAIOutputDTO)
    uncertainty: dict[str, Any] | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class SeverityDTO(BaseModel):
    level: Literal["none", "minor", "moderate", "severe", "unknown"] = "none"
    affected_area_pct: float | None = None
    quality_score: float | None = None
    determinable: bool = True
    method: str = "rule_based_v1"
    note: str | None = None


class ReviewDTO(BaseModel):
    needs_human_review: bool = False
    reasons: list[str] = Field(default_factory=list)
    review_status: Literal["pending", "approved", "flagged", "rejected"] = "pending"
    review_note: str | None = None
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None


class InspectionImageDTO(BaseModel):
    schema_version: str = "1.0"
    id: str
    run_id: str
    filename: str
    image_size: dict[str, int]
    original_image_url: str
    status: str
    error: str | None = None
    processing_time_ms: float = 0.0
    model_results: dict[str, ModelOutputDTO] = Field(default_factory=dict)
    severity: SeverityDTO = Field(default_factory=SeverityDTO)
    review: ReviewDTO = Field(default_factory=ReviewDTO)
    disclaimer: str = DECISION_SUPPORT_DISCLAIMER


class InspectionRunSummaryDTO(BaseModel):
    id: str
    mode: str
    status: str
    label: str
    selected_models: list[str]
    total_images: int
    processed_images: int
    failed_images: int
    defect_images: int = 0
    anomalous_images: int = 0
    review_flagged_images: int = 0
    avg_quality_score: float | None = None
    created_by: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class InspectionRunDetailDTO(InspectionRunSummaryDTO):
    params: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    images: list[InspectionImageDTO] = Field(default_factory=list)
    disclaimer: str = DECISION_SUPPORT_DISCLAIMER


class ReviewUpdateRequest(BaseModel):
    review_status: Literal["pending", "approved", "flagged", "rejected"]
    review_note: str | None = None


class ReportDTO(BaseModel):
    id: str
    run_id: str
    image_id: str | None = None
    format: Literal["pdf", "csv", "json"]
    filename: str
    size_bytes: int
    download_url: str
    created_by: str | None = None
    created_at: datetime


class UserDTO(BaseModel):
    id: str
    username: str
    full_name: str
    role: Literal["admin", "operator"]
    is_active: bool
    created_at: datetime


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    full_name: str = Field(default="", max_length=120)
    password: str = Field(min_length=6, max_length=128)
    role: Literal["admin", "operator"] = "operator"


class UserUpdateRequest(BaseModel):
    full_name: str | None = Field(default=None, max_length=120)
    role: Literal["admin", "operator"] | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=6, max_length=128)


class LoginRequest(BaseModel):
    username: str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=6, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserDTO
