"""ORM models for SurfInspect inspection history, model registry, auth, and reports."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), default="")
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(20), default="operator", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    version: Mapped[str] = mapped_column(String(40), nullable=False)
    family: Mapped[str] = mapped_column(String(40), nullable=False)
    dataset: Mapped[str] = mapped_column(String(120), default="")
    trained_from_scratch: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class InspectionRun(Base):
    __tablename__ = "inspection_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    mode: Mapped[str] = mapped_column(String(16), default="single", nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True, nullable=False)
    label: Mapped[str] = mapped_column(String(160), default="")
    selected_models_json: Mapped[list] = mapped_column(JSON, default=list)
    params_json: Mapped[dict] = mapped_column(JSON, default=dict)
    summary_json: Mapped[dict] = mapped_column(JSON, default=dict)
    total_images: Mapped[int] = mapped_column(Integer, default=0)
    processed_images: Mapped[int] = mapped_column(Integer, default=0)
    failed_images: Mapped[int] = mapped_column(Integer, default=0)
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    images: Mapped[list[InspectionImage]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="InspectionImage.created_at",
    )
    reports: Mapped[list[Report]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class InspectionImage(Base):
    __tablename__ = "inspection_images"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("inspection_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), default="image/png")
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    severity_level: Mapped[str] = mapped_column(String(24), default="none", index=True)
    severity_determinable: Mapped[bool] = mapped_column(Boolean, default=True)
    affected_area_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    needs_human_review: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    review_reasons_json: Mapped[list] = mapped_column(JSON, default=list)
    review_status: Mapped[str] = mapped_column(String(24), default="pending")
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    processing_time_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    run: Mapped[InspectionRun] = relationship(back_populates="images")
    model_outputs: Mapped[list[ModelOutput]] = relationship(
        back_populates="image",
        cascade="all, delete-orphan",
    )


class ModelOutput(Base):
    __tablename__ = "model_outputs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    image_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("inspection_images.id", ondelete="CASCADE"), index=True, nullable=False
    )
    model_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(40), default="0.0.0")
    family: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="success")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)

    # Unsupervised anomaly fields (nullable for supervised models)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_anomalous: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    heatmap_key: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Optional future segmentation & XAI fields
    mask_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    xai_method: Mapped[str | None] = mapped_column(String(48), nullable=True)
    xai_status: Mapped[str] = mapped_column(String(24), default="not_available")
    xai_heatmap_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    uncertainty_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    meta_json: Mapped[dict] = mapped_column(JSON, default=dict)

    image: Mapped[InspectionImage] = relationship(back_populates="model_outputs")
    detections: Mapped[list[Detection]] = relationship(
        back_populates="model_output",
        cascade="all, delete-orphan",
        order_by="Detection.det_index",
    )


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    model_output_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_outputs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    det_index: Mapped[int] = mapped_column(Integer, default=0)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_model_space_json: Mapped[list] = mapped_column(JSON, default=list)
    severity_level: Mapped[str] = mapped_column(String(24), default="minor")
    low_confidence: Mapped[bool] = mapped_column(Boolean, default=False)

    model_output: Mapped[ModelOutput] = relationship(back_populates="detections")


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("inspection_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    image_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    format: Mapped[str] = mapped_column(String(16), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    run: Mapped[InspectionRun] = relationship(back_populates="reports")
