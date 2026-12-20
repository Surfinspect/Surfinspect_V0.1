"""Read-only bridge adapter for the existing SurfInspect Model A detector.

Does NOT modify anything in ../SurfInspect. If PyTorch, the checkpoint, or
the sibling neu_det_yolo repo are absent, this adapter reports unavailable
cleanly so the FastAPI service stays online.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.ml.base import BaseModelAdapter, RawDetection, RawModelResult
from app.schemas.common import ModelCapabilities, ParamFieldSchema


class LegacyModelAAdapter(BaseModelAdapter):
    def __init__(self, entry: dict[str, Any]):
        super().__init__(entry)
        self._model = None

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(bounding_boxes=True)

    def params_schema(self) -> dict[str, ParamFieldSchema]:
        return {
            "obj_thresh": ParamFieldSchema(
                type="float",
                label="Object threshold",
                default=0.35,
                min=0.05,
                max=0.95,
                step=0.05,
            ),
            "nms_thresh": ParamFieldSchema(
                type="float",
                label="NMS IoU threshold",
                default=0.40,
                min=0.05,
                max=0.95,
                step=0.05,
            ),
        }

    def load(self) -> None:
        settings = get_settings()
        legacy_root = settings.legacy_root_path
        inference_dir = legacy_root / "inference"
        ckpt_env = self.params_config.get("checkpoint_env", "SURFINSPECT_MODEL_A_CHECKPOINT")
        ckpt_path = Path(
            os.environ.get(ckpt_env)
            or (legacy_root / self.params_config.get("checkpoint_rel", "models/neu_det_detector_best.pt"))
        ).resolve()

        if not inference_dir.is_dir():
            self.ready = False
            self.unavailable_reason = f"Legacy inference directory not found: {inference_dir}"
            return
        if not ckpt_path.is_file():
            self.ready = False
            self.unavailable_reason = f"Model A checkpoint not found: {ckpt_path}"
            return

        if settings.surfinspect_model_repo and "SURFINSPECT_MODEL_REPO" not in os.environ:
            os.environ["SURFINSPECT_MODEL_REPO"] = settings.surfinspect_model_repo

        try:
            import torch  # noqa: F401
        except ImportError:
            self.ready = False
            self.unavailable_reason = "PyTorch is not installed in this backend environment."
            return

        if str(inference_dir) not in sys.path:
            sys.path.insert(0, str(inference_dir))

        try:
            from model_a_supervised import SupervisedDefectModel

            device_arg = None if settings.default_device == "auto" else settings.default_device
            self._model = SupervisedDefectModel(
                checkpoint_path=str(ckpt_path),
                device=device_arg,
            )
            self.device = str(self._model.detector.device)
            self.classes = list(self._model.detector.class_names)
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
                error=self.unavailable_reason or "Model A is not loaded.",
            )

        t0 = time.perf_counter()
        self._model.obj_thresh = float(params.get("obj_thresh", 0.35))
        self._model.nms_thresh = float(params.get("nms_thresh", 0.40))
        res = self._model.predict_image(str(image_path))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if res.status != "success":
            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="error",
                error=res.error or "Model A inference failed.",
                latency_ms=latency_ms,
            )

        detections = [
            RawDetection(
                class_id=int(d["class_id"]),
                class_name=str(d["class_name"]),
                confidence=float(d["confidence"]),
                bbox=[float(v) for v in d["bbox"]],
                bbox_model_space=[float(v) for v in d.get("bbox_model_space", [])],
            )
            for d in res.detections
        ]
        return RawModelResult(
            model_id=self.model_id,
            model_version=self.version,
            family=self.family,
            status="success",
            latency_ms=latency_ms,
            detections=detections,
            meta={"model_input_size": res.model_input_size},
        )
