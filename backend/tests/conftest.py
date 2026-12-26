"""Shared pytest fixtures with lightweight test-only model adapters."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from app.ml.base import BaseModelAdapter, RawDetection, RawModelResult
from app.schemas.common import ModelCapabilities


class FakeSupervisedAdapter(BaseModelAdapter):
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(bounding_boxes=True)

    def load(self) -> None:
        self.device = "cpu"
        self.ready = True
        self.unavailable_reason = None

    def predict(
        self,
        image_path: Path,
        image_size: tuple[int, int],
        params: dict[str, Any],
    ) -> RawModelResult:
        w, h = image_size
        return RawModelResult(
            model_id=self.model_id,
            model_version=self.version,
            family=self.family,
            status="success",
            latency_ms=1.0,
            detections=[
                RawDetection(
                    class_id=5,
                    class_name="scratches",
                    confidence=0.82,
                    bbox=[w * 0.1, h * 0.2, w * 0.7, h * 0.35],
                    bbox_model_space=[32.0, 64.0, 224.0, 112.0],
                )
            ],
        )


class FakeAnomalyAdapter(BaseModelAdapter):
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(anomaly_score=True, anomaly_heatmap=True)

    def load(self) -> None:
        self.device = "cpu"
        self.ready = True
        self.unavailable_reason = None

    def predict(
        self,
        image_path: Path,
        image_size: tuple[int, int],
        params: dict[str, Any],
    ) -> RawModelResult:
        threshold = float(params.get("anomaly_threshold", 0.35))
        score = 0.42
        buf = io.BytesIO()
        Image.new("RGBA", (32, 32), color=(200, 80, 40, 180)).save(buf, format="PNG")
        return RawModelResult(
            model_id=self.model_id,
            model_version=self.version,
            family=self.family,
            status="success",
            latency_ms=1.0,
            anomaly_score=score,
            anomaly_threshold=threshold,
            is_anomalous=score >= threshold,
            heatmap_png_bytes=buf.getvalue(),
        )


@pytest.fixture()
def test_registry_path(tmp_path: Path) -> Path:
    cfg = {
        "models": [
            {
                "model_id": "test_supervised",
                "adapter": "tests.conftest:FakeSupervisedAdapter",
                "enabled": True,
                "display_name": "Test supervised detector",
                "family": "supervised_detection",
                "version": "1.0.0-test",
                "dataset": "NEU-DET (test)",
                "classes": [
                    "crazing",
                    "inclusion",
                    "patches",
                    "pitted_surface",
                    "rolled-in_scale",
                    "scratches",
                ],
                "params": {},
            },
            {
                "model_id": "test_anomaly",
                "adapter": "tests.conftest:FakeAnomalyAdapter",
                "enabled": True,
                "display_name": "Test anomaly detector",
                "family": "unsupervised_anomaly",
                "version": "1.0.0-test",
                "dataset": "Clean steel (test)",
                "classes": [],
                "params": {},
            },
        ]
    }
    path = tmp_path / "models_registry_test.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path
