"""Deterministic Pillow-only mock adapters for pipeline & UI development.

These require no PyTorch, GPU, or sibling model repos. They let backend,
frontend, analytics, and report generation work end-to-end while real
checkpoints are trained or wired up.
"""

from __future__ import annotations

import hashlib
import io
import random
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageFilter, ImageStat

from app.ml.base import BaseModelAdapter, RawDetection, RawModelResult
from app.schemas.common import ModelCapabilities, ParamFieldSchema

DEFAULT_NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def _seed_from_file(image_path: Path, salt: str) -> int:
    digest = hashlib.sha256()
    digest.update(salt.encode("utf-8"))
    with image_path.open("rb") as fh:
        digest.update(fh.read(65_536))
    return int.from_bytes(digest.digest()[:8], "big")


def _thermal_color(value: float) -> tuple[int, int, int, int]:
    """Map normalized anomaly intensity [0, 1] to a clean inferno-like RGBA color."""
    v = max(0.0, min(1.0, value))
    if v < 0.25:
        t = v / 0.25
        return (int(20 + 60 * t), int(12 + 12 * t), int(60 + 80 * t), int(40 + 80 * t))
    if v < 0.5:
        t = (v - 0.25) / 0.25
        return (int(80 + 115 * t), int(24 + 35 * t), int(140 - 60 * t), int(120 + 55 * t))
    if v < 0.75:
        t = (v - 0.5) / 0.25
        return (int(195 + 55 * t), int(59 + 110 * t), int(80 - 60 * t), int(175 + 40 * t))
    t = (v - 0.75) / 0.25
    return (int(250 + 5 * t), int(169 + 80 * t), int(20 + 130 * t), 225)


class MockSupervisedAdapter(BaseModelAdapter):
    """Simulated supervised detector emitting realistic NEU-DET bounding boxes."""

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(bounding_boxes=True)

    def params_schema(self) -> dict[str, ParamFieldSchema]:
        return {
            "obj_thresh": ParamFieldSchema(
                type="float",
                label="Confidence threshold",
                default=0.35,
                min=0.05,
                max=0.95,
                step=0.05,
                description="Minimum detection confidence kept in results.",
            ),
            "nms_thresh": ParamFieldSchema(
                type="float",
                label="NMS IoU threshold",
                default=0.40,
                min=0.05,
                max=0.95,
                step=0.05,
                description="Overlap suppression threshold.",
            ),
        }

    def load(self) -> None:
        if not self.classes:
            self.classes = list(DEFAULT_NEU_CLASSES)
        self.device = "cpu"
        self.ready = True
        self.unavailable_reason = None

    def predict(
        self,
        image_path: Path,
        image_size: tuple[int, int],
        params: dict[str, Any],
    ) -> RawModelResult:
        t0 = time.perf_counter()
        obj_thresh = float(params.get("obj_thresh", 0.35))
        rng = random.Random(_seed_from_file(image_path, self.model_id))
        img_w, img_h = image_size

        # 20% clean surfaces, otherwise 1-4 simulated defects.
        num_candidates = 0 if rng.random() < 0.20 else rng.randint(1, 4)
        detections: list[RawDetection] = []
        scale_x = 320.0 / float(max(1, img_w))
        scale_y = 320.0 / float(max(1, img_h))

        for _ in range(num_candidates):
            conf = round(rng.uniform(0.32, 0.96), 4)
            if conf < obj_thresh:
                continue
            cls_id = rng.randrange(len(self.classes))
            cls_name = self.classes[cls_id]
            box_w = rng.uniform(0.14, 0.42) * img_w
            box_h = rng.uniform(0.10, 0.36) * img_h
            x1 = rng.uniform(0.03 * img_w, max(0.04 * img_w, img_w - box_w - 0.03 * img_w))
            y1 = rng.uniform(0.03 * img_h, max(0.04 * img_h, img_h - box_h - 0.03 * img_h))
            x2 = min(float(img_w), x1 + box_w)
            y2 = min(float(img_h), y1 + box_h)
            bbox = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            bbox_model = [
                round(x1 * scale_x, 2),
                round(y1 * scale_y, 2),
                round(x2 * scale_x, 2),
                round(y2 * scale_y, 2),
            ]
            detections.append(
                RawDetection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=bbox,
                    bbox_model_space=bbox_model,
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        latency_ms = round((time.perf_counter() - t0) * 1000.0 + rng.uniform(18.0, 55.0), 2)
        return RawModelResult(
            model_id=self.model_id,
            model_version=self.version,
            family=self.family,
            status="success",
            latency_ms=latency_ms,
            detections=detections,
            meta={"simulated": True, "obj_thresh": obj_thresh},
        )


class MockAnomalyAdapter(BaseModelAdapter):
    """Simulated CAE reconstruction-error detector generating a real residual heatmap PNG."""

    DEFAULT_THRESHOLD = 0.38

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(anomaly_score=True, anomaly_heatmap=True)

    def params_schema(self) -> dict[str, ParamFieldSchema]:
        return {
            "anomaly_threshold": ParamFieldSchema(
                type="float",
                label="Anomaly threshold",
                default=self.DEFAULT_THRESHOLD,
                min=0.05,
                max=0.95,
                step=0.01,
                description="Images scoring above this normalized residual are flagged anomalous.",
            ),
        }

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
        t0 = time.perf_counter()
        threshold = float(params.get("anomaly_threshold", self.DEFAULT_THRESHOLD))

        with Image.open(image_path) as img:
            gray = img.convert("L")
            # Resize for fast residual synthesis, then scale overlay back to original size.
            work_w, work_h = 256, max(64, int(256 * (gray.height / max(1, gray.width))))
            work_h = min(256, work_h)
            small = gray.resize((work_w, work_h), Image.Resampling.BILINEAR)
            smooth = small.filter(ImageFilter.GaussianBlur(radius=9))
            diff = ImageChops.difference(small, smooth).filter(ImageFilter.GaussianBlur(radius=2))

            stat = ImageStat.Stat(diff)
            mean_err = stat.mean[0] / 255.0
            max_err = diff.getextrema()[1] / 255.0
            # Stable normalized anomaly score combining local spike and global texture deviation.
            raw_score = min(1.0, (mean_err * 3.8) + (max_err * 0.42))
            score = round(raw_score, 4)

            scale_div = max(12.0, float(diff.getextrema()[1]))
            heatmap = Image.new("RGBA", (work_w, work_h))
            src_pixels = diff.load()
            dst_pixels = heatmap.load()
            for y in range(work_h):
                for x in range(work_w):
                    norm = (src_pixels[x, y] / scale_div) ** 1.15
                    dst_pixels[x, y] = _thermal_color(norm)

            heatmap_full = heatmap.resize(image_size, Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            heatmap_full.save(buf, format="PNG")
            heatmap_bytes = buf.getvalue()

        latency_ms = round((time.perf_counter() - t0) * 1000.0 + 12.0, 2)
        return RawModelResult(
            model_id=self.model_id,
            model_version=self.version,
            family=self.family,
            status="success",
            latency_ms=latency_ms,
            anomaly_score=score,
            anomaly_threshold=threshold,
            is_anomalous=score >= threshold,
            anomaly_metric_name="simulated_local_residual",
            heatmap_png_bytes=heatmap_bytes,
            meta={
                "simulated": True,
                "mean_residual": round(mean_err, 5),
                "max_residual": round(max_err, 5),
            },
        )
