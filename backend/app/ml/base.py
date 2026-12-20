"""Abstract interfaces for SurfInspect model adapters and future XAI/severity plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.schemas.common import ModelCapabilities, ModelInfoDTO, ParamFieldSchema


@dataclass
class RawDetection:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]  # [x1, y1, x2, y2] in original image pixels
    bbox_model_space: list[float] = field(default_factory=list)


@dataclass
class RawModelResult:
    """Adapter-level prediction output before DB persistence and severity scoring."""

    model_id: str
    model_version: str
    family: str
    status: str = "success"  # "success" | "error"
    error: str | None = None
    latency_ms: float = 0.0
    detections: list[RawDetection] = field(default_factory=list)
    anomaly_score: float | None = None
    anomaly_threshold: float | None = None
    is_anomalous: bool | None = None
    anomaly_metric_name: str = "reconstruction_error"
    heatmap_png_bytes: bytes | None = None
    mask_png_bytes: bytes | None = None
    xai_method: str | None = None
    xai_status: str = "not_available"
    xai_heatmap_png_bytes: bytes | None = None
    uncertainty: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class BaseModelAdapter(ABC):
    """Uniform plugin interface implemented by every SurfInspect ML model."""

    def __init__(self, entry: dict[str, Any]):
        self.entry = entry
        self.model_id: str = entry["model_id"]
        self.display_name: str = entry.get("display_name", self.model_id)
        self.family: str = entry.get("family", "supervised_detection")
        self.version: str = str(entry.get("version", "0.1.0"))
        self.dataset: str = entry.get("dataset", "")
        self.trained_from_scratch: bool | None = entry.get("trained_from_scratch")
        self.description: str = entry.get("description", "")
        self.caveat: str | None = entry.get("caveat")
        self.classes: list[str] = list(entry.get("classes") or [])
        self.params_config: dict[str, Any] = dict(entry.get("params") or {})

        self.ready: bool = False
        self.unavailable_reason: str | None = "Not initialized."
        self.device: str = "cpu"

    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """Declare what outputs this model produces so the UI adapts automatically."""

    def params_schema(self) -> dict[str, ParamFieldSchema]:
        """Declare user-adjustable inference controls rendered dynamically by the UI."""
        return {}

    @abstractmethod
    def load(self) -> None:
        """Attempt to load weights/dependencies. On failure, set ready=False and unavailable_reason."""

    @abstractmethod
    def predict(
        self,
        image_path: Path,
        image_size: tuple[int, int],
        params: dict[str, Any],
    ) -> RawModelResult:
        """Run inference on a single validated image file."""

    def info(self) -> ModelInfoDTO:
        return ModelInfoDTO(
            model_id=self.model_id,
            display_name=self.display_name,
            family=self.family,
            version=self.version,
            status="ready" if self.ready else "unavailable",
            unavailable_reason=None if self.ready else self.unavailable_reason,
            device=self.device,
            dataset=self.dataset,
            trained_from_scratch=self.trained_from_scratch,
            description=self.description,
            caveat=self.caveat,
            classes=self.classes,
            capabilities=self.capabilities(),
            params_schema=self.params_schema(),
        )
