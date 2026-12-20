"""Read-only bridge adapter for the existing SurfInspect Model B autoencoder.

Does NOT modify anything in ../SurfInspect. If PyTorch, the calibrated
checkpoint, or the sibling autoencoder repo are missing, it cleanly reports
status="unavailable" with the exact reason.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.ml.base import BaseModelAdapter, RawModelResult
from app.schemas.common import ModelCapabilities


class LegacyModelBAdapter(BaseModelAdapter):
    def __init__(self, entry: dict[str, Any]):
        super().__init__(entry)
        self._model = None
        self._calibration_threshold: float | None = None

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            anomaly_score=True,
            anomaly_heatmap=True,
        )

    def load(self) -> None:
        settings = get_settings()
        legacy_root = settings.legacy_root_path
        inference_dir = legacy_root / "inference"
        ckpt_env = self.params_config.get("checkpoint_env", "SURFINSPECT_AUTOENCODER_CHECKPOINT")
        ckpt_path = Path(
            os.environ.get(ckpt_env)
            or (legacy_root / self.params_config.get("checkpoint_rel", "models/autoencoder_best.pt"))
        ).resolve()

        cal_path = (
            legacy_root / self.params_config.get("calibration_rel", "models/calibration.json")
        ).resolve()
        if cal_path.is_file():
            try:
                cal = json.loads(cal_path.read_text(encoding="utf-8"))
                self._calibration_threshold = float(cal.get("tile_error_p99"))
            except Exception:
                self._calibration_threshold = None

        if not inference_dir.is_dir():
            self.ready = False
            self.unavailable_reason = f"Legacy inference directory not found: {inference_dir}"
            return
        if not ckpt_path.is_file():
            self.ready = False
            self.unavailable_reason = f"Model B checkpoint not found: {ckpt_path}"
            return

        if settings.surfinspect_autoencoder_repo and "SURFINSPECT_AUTOENCODER_REPO" not in os.environ:
            os.environ["SURFINSPECT_AUTOENCODER_REPO"] = settings.surfinspect_autoencoder_repo

        try:
            import torch  # noqa: F401
        except ImportError:
            self.ready = False
            self.unavailable_reason = "PyTorch is not installed in this backend environment."
            return

        if str(inference_dir) not in sys.path:
            sys.path.insert(0, str(inference_dir))

        try:
            from model_b_autoencoder import AutoencoderAnomalyModel

            device_arg = None if settings.default_device == "auto" else settings.default_device
            self._model = AutoencoderAnomalyModel(
                checkpoint_path=str(ckpt_path),
                device=device_arg,
            )
            self.device = str(self._model.device)
            self.ready = True
            self.unavailable_reason = None
        except Exception as exc:
            self.ready = False
            self.unavailable_reason = str(exc)

    def predict(
        self,
        image_path: Path,
        image_size: tuple[int, int],
        params: dict[str, Any],
    ) -> RawModelResult:
        if not self.ready or self._model is None:
            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="error",
                error=self.unavailable_reason or "Model B is not loaded.",
            )

        t0 = time.perf_counter()
        res = self._model.predict_image(str(image_path))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if res.status != "success":
            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="error",
                error=res.error or "Model B inference failed.",
                latency_ms=latency_ms,
            )

        heatmap_bytes = None
        if res.heatmap_png and "," in res.heatmap_png:
            try:
                heatmap_bytes = base64.b64decode(res.heatmap_png.split(",", 1)[1])
            except Exception:
                heatmap_bytes = None

        score = float(res.error_p99) if res.error_p99 is not None else None
        threshold = self._calibration_threshold
        is_anomalous = (
            score >= threshold if score is not None and threshold is not None else None
        )
        return RawModelResult(
            model_id=self.model_id,
            model_version=self.version,
            family=self.family,
            status="success",
            latency_ms=latency_ms,
            anomaly_score=score,
            anomaly_threshold=threshold,
            is_anomalous=is_anomalous,
            anomaly_metric_name="tile_error_p99",
            heatmap_png_bytes=heatmap_bytes,
            meta={
                "error_mean": res.error_mean,
                "error_max": res.error_max,
                "vmax": res.vmax,
                "tiles_scored": res.tiles_scored,
                "is_panel_figure": True,
            },
        )
