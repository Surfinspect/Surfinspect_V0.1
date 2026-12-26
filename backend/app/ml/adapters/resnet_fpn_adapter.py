"""Self-contained PyTorch adapter for SurfInspect ResNet-34 + FPN supervised detectors.

Loads Phase 4 (or earlier compatible) checkpoints directly from backend/models/
with zero runtime dependency on external training repositories. If PyTorch or the
checkpoint file is missing, the adapter reports status="unavailable" cleanly so
the FastAPI service and CPU-only CI continue running normally.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import BACKEND_ROOT, get_settings
from app.ml.base import BaseModelAdapter, RawDetection, RawModelResult
from app.ml.xai.gradcam import (
    VALID_GRADCAM_TARGETS,
    DetectionTarget,
    FPNGradCAMHook,
    compute_fpn_gradcam,
    validate_gradcam_target,
)
from app.schemas.common import ModelCapabilities, ParamFieldSchema

FPN_GRADCAM_LAYERS = ("smooth_p3", "smooth_p4", "smooth_p5")

DEFAULT_IMG_SIZE = 320
DEFAULT_FPN_STRIDES = (8, 16, 32)
DEFAULT_FPN_SCALES = ((24, 38), (60, 96), (144, 224))
DEFAULT_ASPECT_RATIOS = (0.18, 0.45, 1.0, 2.2, 5.5)


def _resolve_backend_path(rel_or_abs: str | None, env_var: str | None = None) -> Path | None:
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val:
            return Path(env_val).resolve()
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = BACKEND_ROOT / p
    return p.resolve()


def _load_per_class_thresholds(
    thresholds_path: Path,
    class_names: list[str],
    key: str = "per_class_thresholds",
    fallback: float = 0.35,
) -> list[float]:
    raw = json.loads(thresholds_path.read_text(encoding="utf-8"))
    mapping = raw.get(key) or raw.get("per_class_thresholds") or {}
    default_thr = float(raw.get("global_threshold", fallback))
    return [float(mapping.get(name, default_thr)) for name in class_names]


def _generate_anchors_np(
    img_size: int,
    fpn_strides: tuple[int, ...],
    fpn_scales: tuple[tuple[int, ...], ...],
    aspect_ratios: tuple[float, ...],
):
    import numpy as np

    anchors = []
    for stride, scales in zip(fpn_strides, fpn_scales):
        grid_size = img_size // stride
        for row in range(grid_size):
            cy = (row + 0.5) * stride
            for col in range(grid_size):
                cx = (col + 0.5) * stride
                for scale in scales:
                    for ratio in aspect_ratios:
                        w = scale * math.sqrt(ratio)
                        h = scale / math.sqrt(ratio)
                        anchors.append((cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0))
    return np.asarray(anchors, dtype=np.float32)


def _iou_batch_np(boxes_a, boxes_b):
    import numpy as np

    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])
    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter_area = inter_w * inter_h
    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * np.clip(
        boxes_a[:, 3] - boxes_a[:, 1], 0, None
    )
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0, None
    )
    union = np.clip(area_a[:, None] + area_b[None, :] - inter_area, 1e-9, None)
    return inter_area / union


def _nms_greedy_per_class(boxes, scores, classes, iou_threshold: float, indices=None):
    import numpy as np

    if len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    src_idx = np.arange(len(boxes), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    keep_all: list[int] = []
    for c in np.unique(classes):
        class_mask = np.where(classes == c)[0]
        c_boxes = boxes[class_mask]
        order = scores[class_mask].argsort()[::-1]
        while order.size > 0:
            current = order[0]
            keep_all.append(int(class_mask[current]))
            if order.size == 1:
                break
            rest = order[1:]
            ious = _iou_batch_np(c_boxes[current : current + 1], c_boxes[rest])[0]
            order = rest[ious <= iou_threshold]
    keep_arr = np.asarray(keep_all, dtype=np.int64)
    keep_arr = keep_arr[np.argsort(-scores[keep_arr])]
    return boxes[keep_arr], scores[keep_arr], classes[keep_arr], src_idx[keep_arr]


def _soft_nms_per_class(
    boxes,
    scores,
    classes,
    iou_threshold: float,
    sigma: float,
    score_threshold: float,
    method: str,
    indices=None,
):
    import numpy as np

    if len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    src_idx = np.arange(len(boxes), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    keep_indices = []
    keep_scores = []
    for c in np.unique(classes):
        class_mask = np.where(classes == c)[0]
        remaining_idx = np.arange(len(class_mask), dtype=np.int64)
        remaining_scores = np.asarray(scores[class_mask], dtype=np.float32).copy()
        c_boxes = boxes[class_mask]
        c_keep_idx: list[int] = []
        c_keep_scores: list[float] = []
        while remaining_idx.size > 0:
            best_pos = int(np.argmax(remaining_scores))
            best_idx = int(remaining_idx[best_pos])
            best_score = float(remaining_scores[best_pos])
            if best_score < score_threshold:
                break
            c_keep_idx.append(best_idx)
            c_keep_scores.append(best_score)
            if remaining_idx.size == 1:
                break
            mask = np.ones(remaining_idx.size, dtype=bool)
            mask[best_pos] = False
            remaining_idx = remaining_idx[mask]
            remaining_scores = remaining_scores[mask]
            ious = _iou_batch_np(c_boxes[best_idx : best_idx + 1], c_boxes[remaining_idx])[0]
            if method == "gaussian":
                decay = np.exp(-(ious**2) / max(float(sigma), 1e-6))
            else:
                decay = np.where(ious > iou_threshold, 1.0 - ious, 1.0)
            remaining_scores = remaining_scores * decay
            alive = remaining_scores >= score_threshold
            remaining_idx = remaining_idx[alive]
            remaining_scores = remaining_scores[alive]
        if c_keep_idx:
            keep_indices.append(class_mask[np.asarray(c_keep_idx, dtype=np.int64)])
            keep_scores.append(np.asarray(c_keep_scores, dtype=np.float32))
    if not keep_indices:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    all_idx = np.concatenate(keep_indices, axis=0)
    all_scores = np.concatenate(keep_scores, axis=0)
    order = np.argsort(-all_scores)
    chosen = all_idx[order]
    return boxes[chosen], all_scores[order], classes[chosen], src_idx[chosen]


def _apply_nms(
    boxes,
    scores,
    classes,
    nms_thresh: float,
    nms_mode: str,
    soft_nms_sigma: float,
    score_threshold: float,
    indices=None,
):
    if nms_mode == "greedy":
        return _nms_greedy_per_class(boxes, scores, classes, iou_threshold=nms_thresh, indices=indices)
    if nms_mode == "soft_gaussian":
        return _soft_nms_per_class(
            boxes,
            scores,
            classes,
            iou_threshold=nms_thresh,
            sigma=soft_nms_sigma,
            score_threshold=score_threshold,
            method="gaussian",
            indices=indices,
        )
    if nms_mode == "soft_linear":
        return _soft_nms_per_class(
            boxes,
            scores,
            classes,
            iou_threshold=nms_thresh,
            sigma=soft_nms_sigma,
            score_threshold=score_threshold,
            method="linear",
            indices=indices,
        )
    raise ValueError(f"Unsupported nms_mode: {nms_mode!r}")


def _match_unflipped_anchors(kept_boxes, kept_scores, kept_classes, cand_boxes, cand_scores, cand_classes, cand_anchors):
    """Map kept (possibly WBF-fused) boxes to their best matching unflipped anchor indices."""
    import numpy as np

    targets: list[DetectionTarget] = []
    if len(kept_boxes) == 0 or len(cand_boxes) == 0:
        return targets

    for box, score, cls_id in zip(kept_boxes, kept_scores, kept_classes):
        same_cls = np.where(cand_classes == cls_id)[0]
        pool = same_cls if len(same_cls) > 0 else np.arange(len(cand_boxes), dtype=np.int64)
        ious = _iou_batch_np(box[None, :], cand_boxes[pool])[0]
        # Prefer high IoU candidates; tie-break with candidate confidence
        best_pos = int(np.argmax(ious * 1.0 + 0.01 * cand_scores[pool]))
        best_i = int(pool[best_pos])
        targets.append(
            DetectionTarget(
                anchor_idx=int(cand_anchors[best_i]),
                class_id=int(cls_id),
                score=float(score),
            )
        )
    return targets


def _merge_boxes_wbf(boxes, scores, classes, n_views: int = 2, iou_threshold: float = 0.55):
    import numpy as np

    if len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    fused_boxes = []
    fused_scores = []
    fused_classes = []
    for c in np.unique(classes):
        mask = np.where(classes == c)[0]
        c_boxes = boxes[mask]
        c_scores = scores[mask]
        order = np.argsort(-c_scores)
        c_boxes = c_boxes[order]
        c_scores = c_scores[order]
        clusters = []
        cluster_boxes = []
        for box, score in zip(c_boxes, c_scores):
            if not cluster_boxes:
                clusters.append([box * score, float(score), [float(score)]])
                cluster_boxes.append(box.copy())
                continue
            ious = _iou_batch_np(box[None, :], np.asarray(cluster_boxes, dtype=np.float32))[0]
            best_ci = int(ious.argmax())
            if ious[best_ci] >= iou_threshold:
                clusters[best_ci][0] = clusters[best_ci][0] + box * score
                clusters[best_ci][1] = clusters[best_ci][1] + float(score)
                clusters[best_ci][2].append(float(score))
                cluster_boxes[best_ci] = clusters[best_ci][0] / max(clusters[best_ci][1], 1e-6)
            else:
                clusters.append([box * score, float(score), [float(score)]])
                cluster_boxes.append(box.copy())
        for wbox_sum, w_sum, mem_scores in clusters:
            fused_boxes.append(wbox_sum / max(w_sum, 1e-6))
            fused_scores.append(float(sum(mem_scores) / max(n_views, len(mem_scores))))
            fused_classes.append(int(c))
    fused_boxes_np = np.asarray(fused_boxes, dtype=np.float32)
    fused_scores_np = np.asarray(fused_scores, dtype=np.float32)
    fused_classes_np = np.asarray(fused_classes, dtype=np.int64)
    order = np.argsort(-fused_scores_np)
    return fused_boxes_np[order], fused_scores_np[order], fused_classes_np[order]


def _build_resnet_fpn_model(num_classes: int, num_anchors_per_cell: int, fpn_channels: int = 256):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import resnet34

    class ConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class ResNetFPNDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = int(num_classes)
            self.num_anchors_per_cell = int(num_anchors_per_cell)

            backbone = resnet34(weights=None)
            self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4

            self.lat_c3 = nn.Conv2d(128, fpn_channels, kernel_size=1)
            self.lat_c4 = nn.Conv2d(256, fpn_channels, kernel_size=1)
            self.lat_c5 = nn.Conv2d(512, fpn_channels, kernel_size=1)

            self.smooth_p3 = ConvBlock(fpn_channels, fpn_channels)
            self.smooth_p4 = ConvBlock(fpn_channels, fpn_channels)
            self.smooth_p5 = ConvBlock(fpn_channels, fpn_channels)

            self.cls_tower = nn.Sequential(
                ConvBlock(fpn_channels, fpn_channels),
                ConvBlock(fpn_channels, fpn_channels),
            )
            self.box_tower = nn.Sequential(
                ConvBlock(fpn_channels, fpn_channels),
                ConvBlock(fpn_channels, fpn_channels),
            )

            self.obj_head = nn.Conv2d(fpn_channels, self.num_anchors_per_cell, kernel_size=1)
            self.cls_head = nn.Conv2d(
                fpn_channels, self.num_anchors_per_cell * self.num_classes, kernel_size=1
            )
            self.box_head = nn.Conv2d(fpn_channels, self.num_anchors_per_cell * 4, kernel_size=1)

        def _forward_head_level(self, feat):
            b = feat.size(0)
            cls_feat = self.cls_tower(feat)
            box_feat = self.box_tower(feat)
            obj = self.obj_head(cls_feat).permute(0, 2, 3, 1).contiguous().view(b, -1)
            cls_logits = (
                self.cls_head(cls_feat)
                .permute(0, 2, 3, 1)
                .contiguous()
                .view(b, -1, self.num_classes)
            )
            box_deltas = self.box_head(box_feat).permute(0, 2, 3, 1).contiguous().view(b, -1, 4)
            return obj, cls_logits, box_deltas

        def forward(self, x):
            x = self.stem(x)
            x = self.layer1(x)
            c3 = self.layer2(x)
            c4 = self.layer3(c3)
            c5 = self.layer4(c4)

            p5 = self.lat_c5(c5)
            p4 = self.lat_c4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
            p3 = self.lat_c3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")

            levels = (self.smooth_p3(p3), self.smooth_p4(p4), self.smooth_p5(p5))
            objs, clss, boxes = zip(*(self._forward_head_level(lvl) for lvl in levels))
            return torch.cat(objs, dim=1), torch.cat(clss, dim=1), torch.cat(boxes, dim=1)

    return ResNetFPNDetector()


class ResNetFPNDetectorAdapter(BaseModelAdapter):
    """Inference adapter for ResNet-34 + FPN NEU-DET defect detector checkpoints."""

    def __init__(self, entry: dict[str, Any]):
        super().__init__(entry)
        self._model = None
        self._anchors_t = None
        self._torch_device = None
        self._cfg: dict[str, Any] = {}
        self._thresholds_path: Path | None = None
        self._lock = threading.Lock()

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(bounding_boxes=True, gradcam=True)

    def params_schema(self) -> dict[str, ParamFieldSchema]:
        default_nms_mode = str(self.params_config.get("default_nms_mode", "greedy"))
        default_tta = bool(self.params_config.get("default_tta_hflip", False))
        schema: dict[str, ParamFieldSchema] = {
            "obj_thresh": ParamFieldSchema(
                type="float",
                label="Object threshold",
                default=float(self.params_config.get("default_obj_thresh", 0.35)),
                min=0.05,
                max=0.95,
                step=0.05,
            ),
            "nms_thresh": ParamFieldSchema(
                type="float",
                label="NMS IoU threshold",
                default=float(self.params_config.get("default_nms_thresh", 0.40)),
                min=0.05,
                max=0.95,
                step=0.05,
            ),
            "nms_mode": ParamFieldSchema(
                type="select",
                label="NMS mode",
                default=default_nms_mode,
                options=["greedy", "soft_gaussian", "soft_linear"],
            ),
            "tta_hflip": ParamFieldSchema(
                type="bool",
                label="Horizontal-flip TTA (WBF)",
                default=default_tta,
                description="Average original and horizontally flipped predictions using Weighted Box Fusion.",
            ),
            "enable_gradcam": ParamFieldSchema(
                type="bool",
                label="Enable Grad-CAM explainability",
                default=False,
                description="Compute a Grad-CAM sensitivity overlay from FPN layers for detected defects.",
            ),
            "gradcam_target": ParamFieldSchema(
                type="select",
                label="Grad-CAM target",
                default="top_detection",
                options=list(VALID_GRADCAM_TARGETS),
                description="Explain only the top detection or aggregate all kept detections.",
            ),
        }
        if self.params_config.get("thresholds_rel"):
            schema["use_per_class_thresh"] = ParamFieldSchema(
                type="bool",
                label="Use calibrated per-class thresholds",
                default=bool(self.params_config.get("default_use_per_class_thresh", True)),
                description="Apply validation-calibrated per-class F1 thresholds instead of the global object threshold.",
            )
        return schema

    def load(self) -> None:
        settings = get_settings()
        ckpt_path = _resolve_backend_path(
            self.params_config.get("checkpoint_rel"),
            self.params_config.get("checkpoint_env"),
        )
        if ckpt_path is None or not ckpt_path.is_file():
            self.ready = False
            self.unavailable_reason = f"Checkpoint not found: {ckpt_path}"
            return

        self._thresholds_path = _resolve_backend_path(
            self.params_config.get("thresholds_rel"),
            self.params_config.get("thresholds_env"),
        )
        if self._thresholds_path is not None and not self._thresholds_path.is_file():
            self._thresholds_path = None

        try:
            import numpy  # noqa: F401
            import torch
            import torchvision  # noqa: F401
        except ImportError as exc:
            self.ready = False
            self.unavailable_reason = f"Missing ML dependency in backend environment: {exc}"
            return

        try:
            if settings.default_device == "auto":
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                device = torch.device(settings.default_device)

            payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            if isinstance(payload, dict) and "model_state" in payload:
                img_size = int(payload.get("img_size", DEFAULT_IMG_SIZE))
                num_classes = int(payload.get("num_classes", len(self.classes) or 6))
                ckpt_classes = payload.get("class_names")
                fpn_strides = tuple(int(s) for s in payload.get("fpn_strides", DEFAULT_FPN_STRIDES))
                fpn_scales = tuple(
                    tuple(int(v) for v in sc) for sc in payload.get("fpn_scales", DEFAULT_FPN_SCALES)
                )
                aspect_ratios = tuple(float(r) for r in payload.get("aspect_ratios", DEFAULT_ASPECT_RATIOS))
                imagenet_norm = bool(payload.get("imagenet_norm", True))
                epoch = payload.get("epoch")
                is_ema = bool(payload.get("is_ema", False))
                loss_mode = (payload.get("loss_config") or {}).get("loss_mode")
                state = payload["model_state"]
            else:
                img_size = DEFAULT_IMG_SIZE
                num_classes = len(self.classes) or 6
                ckpt_classes = None
                fpn_strides = DEFAULT_FPN_STRIDES
                fpn_scales = DEFAULT_FPN_SCALES
                aspect_ratios = DEFAULT_ASPECT_RATIOS
                imagenet_norm = True
                epoch = None
                is_ema = False
                loss_mode = None
                state = payload

            class_names = [str(c) for c in (ckpt_classes or self.classes)]
            if len(class_names) != num_classes:
                raise ValueError(
                    f"Checkpoint num_classes={num_classes} does not match class_names length {len(class_names)}"
                )

            num_anchors_per_cell = len(fpn_scales[0]) * len(aspect_ratios)
            level_ranges: list[tuple[int, int]] = []
            offset = 0
            for stride, scales in zip(fpn_strides, fpn_scales):
                grid = img_size // stride
                count = grid * grid * len(scales) * len(aspect_ratios)
                level_ranges.append((offset, offset + count))
                offset += count

            model = _build_resnet_fpn_model(num_classes, num_anchors_per_cell).to(device)
            model.load_state_dict(state, strict=True)
            model.eval()

            anchors_np = _generate_anchors_np(img_size, fpn_strides, fpn_scales, aspect_ratios)
            self._anchors_t = torch.from_numpy(anchors_np).to(device)
            self._model = model
            self._torch_device = device
            self._cfg = {
                "img_size": img_size,
                "imagenet_norm": imagenet_norm,
                "checkpoint": str(ckpt_path),
                "epoch": epoch,
                "is_ema": is_ema,
                "loss_mode": loss_mode,
                "num_anchors": int(anchors_np.shape[0]),
                "level_ranges": level_ranges,
            }
            self.device = str(device)
            self.classes = class_names
            self.ready = True
            self.unavailable_reason = None
        except Exception as exc:
            self._model = None
            self._anchors_t = None
            self.ready = False
            self.unavailable_reason = str(exc)

    def _decode_candidates(
        self,
        objectness,
        class_logits,
        box_deltas,
        img_size: int,
        pre_thresh: float,
        flip_horizontal: bool = False,
    ):
        import numpy as np
        import torch

        anchors = self._anchors_t.float()
        deltas = box_deltas[0].float()
        anchor_cx = (anchors[:, 0] + anchors[:, 2]) / 2.0
        anchor_cy = (anchors[:, 1] + anchors[:, 3]) / 2.0
        anchor_w = torch.clamp(anchors[:, 2] - anchors[:, 0], min=1e-6)
        anchor_h = torch.clamp(anchors[:, 3] - anchors[:, 1], min=1e-6)
        dw = torch.clamp(deltas[:, 2], min=-10.0, max=10.0)
        dh = torch.clamp(deltas[:, 3], min=-10.0, max=10.0)
        pred_cx = deltas[:, 0] * anchor_w + anchor_cx
        pred_cy = deltas[:, 1] * anchor_h + anchor_cy
        pred_w = torch.exp(dw) * anchor_w
        pred_h = torch.exp(dh) * anchor_h
        decoded = torch.stack(
            [pred_cx - pred_w / 2.0, pred_cy - pred_h / 2.0, pred_cx + pred_w / 2.0, pred_cy + pred_h / 2.0],
            dim=1,
        ).clamp(min=0.0, max=float(img_size))

        if flip_horizontal:
            x1 = float(img_size) - decoded[:, 2]
            x2 = float(img_size) - decoded[:, 0]
            decoded = torch.stack([x1, decoded[:, 1], x2, decoded[:, 3]], dim=1).clamp(
                min=0.0, max=float(img_size)
            )

        obj_scores = torch.sigmoid(objectness)[0]
        class_probs = torch.softmax(class_logits[0], dim=-1)
        class_conf, class_idx = class_probs.max(dim=-1)
        combined = obj_scores * class_conf

        keep_mask = combined > pre_thresh
        if keep_mask.sum() == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64),
            )
        anchor_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
        boxes_t = decoded[keep_mask]
        scores_t = combined[keep_mask]
        classes_t = class_idx[keep_mask]
        if scores_t.numel() > 1000:
            topk = torch.topk(scores_t, k=1000).indices
            boxes_t = boxes_t[topk]
            scores_t = scores_t[topk]
            classes_t = classes_t[topk]
            anchor_indices = anchor_indices[topk]
        return (
            boxes_t.detach().cpu().numpy(),
            scores_t.detach().cpu().numpy(),
            classes_t.detach().cpu().numpy(),
            anchor_indices.detach().cpu().numpy(),
        )

    def predict(
        self,
        image_path: Path,
        image_size: tuple[int, int],
        params: dict[str, Any],
    ) -> RawModelResult:
        if not self.ready or self._model is None or self._anchors_t is None:
            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="error",
                error=self.unavailable_reason or "Model is not loaded.",
            )

        import numpy as np
        import torch
        from PIL import Image

        t0 = time.perf_counter()
        img_size = int(self._cfg.get("img_size", DEFAULT_IMG_SIZE))
        imagenet_norm = bool(self._cfg.get("imagenet_norm", True))

        obj_thresh = float(params.get("obj_thresh", self.params_config.get("default_obj_thresh", 0.35)))
        nms_thresh = float(params.get("nms_thresh", self.params_config.get("default_nms_thresh", 0.40)))
        nms_mode = str(params.get("nms_mode", self.params_config.get("default_nms_mode", "greedy")))
        tta_hflip = bool(params.get("tta_hflip", self.params_config.get("default_tta_hflip", False)))
        soft_nms_sigma = float(params.get("soft_nms_sigma", self.params_config.get("soft_nms_sigma", 0.5)))
        use_pc = bool(
            params.get(
                "use_per_class_thresh",
                self.params_config.get("default_use_per_class_thresh", self._thresholds_path is not None),
            )
        )
        enable_gradcam = bool(params.get("enable_gradcam", False))
        raw_gradcam_target = params.get("gradcam_target", "top_detection")
        gradcam_target_error: str | None = None
        try:
            gradcam_target = validate_gradcam_target(str(raw_gradcam_target))
        except ValueError as exc:
            gradcam_target = "top_detection"
            gradcam_target_error = str(exc)

        per_class_thresh = None
        if use_pc and self._thresholds_path is not None:
            thr_key = "per_class_thresholds_tta" if tta_hflip else "per_class_thresholds"
            per_class_thresh = _load_per_class_thresholds(
                self._thresholds_path, self.classes, key=thr_key, fallback=obj_thresh
            )

        pre_thresh = min(per_class_thresh) if per_class_thresh is not None else obj_thresh
        soft_floor = max(0.001, min(pre_thresh, 0.01))

        xai_method: str | None = None
        xai_status = "not_available"
        xai_heatmap_bytes: bytes | None = None
        xai_meta: dict[str, Any] = {}

        try:
            with Image.open(image_path) as raw_img:
                rgb = raw_img.convert("RGB")
                orig_w, orig_h = rgb.size
                resized = rgb.resize((img_size, img_size), Image.BILINEAR)

            arr = np.asarray(resized, dtype=np.float32) / 255.0
            chw = arr.transpose(2, 0, 1)
            if imagenet_norm:
                mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
                std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
                chw = (chw - mean) / std
            tensor = torch.from_numpy(chw).unsqueeze(0).to(self._torch_device)

            with self._lock:
                self._model.eval()
                if enable_gradcam and gradcam_target_error is None:
                    # Single gradient-enabled forward pass on the unflipped view only.
                    # Never accumulates gradients on parameters and always cleans up hooks.
                    with FPNGradCAMHook(self._model, FPN_GRADCAM_LAYERS) as hook:
                        with torch.enable_grad():
                            obj_orig, cls_orig, box_orig = self._model(tensor)
                        saved_activations = dict(hook.activations)
                    b1, s1, c1, a1 = self._decode_candidates(
                        obj_orig.detach(), cls_orig.detach(), box_orig.detach(), img_size, pre_thresh, False
                    )
                    if tta_hflip:
                        with torch.no_grad():
                            flipped = torch.flip(tensor, dims=[-1])
                            obj_flip, cls_flip, box_flip = self._model(flipped)
                        b2, s2, c2, a2 = self._decode_candidates(
                            obj_flip, cls_flip, box_flip, img_size, pre_thresh, True
                        )
                        b1_n, s1_n, c1_n, a1_n = _apply_nms(
                            b1, s1, c1, nms_thresh, "greedy", soft_nms_sigma, soft_floor, indices=a1
                        )
                        b2_n, s2_n, c2_n, _ = _apply_nms(
                            b2, s2, c2, nms_thresh, "greedy", soft_nms_sigma, soft_floor, indices=a2
                        )
                        boxes_np, scores_np, classes_np = _merge_boxes_wbf(
                            np.concatenate([b1_n, b2_n], axis=0),
                            np.concatenate([s1_n, s2_n], axis=0),
                            np.concatenate([c1_n, c2_n], axis=0),
                            n_views=2,
                            iou_threshold=0.55,
                        )
                        cand_indices = None
                    else:
                        boxes_np, scores_np, classes_np, cand_indices = b1, s1, c1, a1

                    boxes_out, scores_out, classes_out, kept_anchors = _apply_nms(
                        boxes_np, scores_np, classes_np, nms_thresh, nms_mode, soft_nms_sigma, soft_floor, indices=cand_indices
                    )
                    if per_class_thresh is not None and len(boxes_out) > 0:
                        thr_arr = np.asarray(per_class_thresh, dtype=np.float32)
                        keep = scores_out >= thr_arr[classes_out]
                        boxes_out, scores_out, classes_out, kept_anchors = (
                            boxes_out[keep], scores_out[keep], classes_out[keep], kept_anchors[keep]
                        )
                    elif len(boxes_out) > 0:
                        keep = scores_out >= obj_thresh
                        boxes_out, scores_out, classes_out, kept_anchors = (
                            boxes_out[keep], scores_out[keep], classes_out[keep], kept_anchors[keep]
                        )

                    if len(boxes_out) > 100:
                        boxes_out, scores_out, classes_out, kept_anchors = (
                            boxes_out[:100], scores_out[:100], classes_out[:100], kept_anchors[:100]
                        )

                    xai_method = "gradcam"
                    if len(boxes_out) == 0:
                        xai_status = "not_available"
                        xai_meta = {"xai_target": gradcam_target, "xai_explained_count": 0}
                    else:
                        if tta_hflip:
                            targets = _match_unflipped_anchors(
                                boxes_out, scores_out, classes_out, b1, s1, c1, a1
                            )
                        else:
                            targets = [
                                DetectionTarget(anchor_idx=int(a), class_id=int(c), score=float(s))
                                for a, c, s in zip(kept_anchors, classes_out, scores_out)
                            ]
                        try:
                            cam_res = compute_fpn_gradcam(
                                objectness=obj_orig,
                                class_logits=cls_orig,
                                activations=saved_activations,
                                layer_names=FPN_GRADCAM_LAYERS,
                                targets=targets,
                                target_mode=gradcam_target,
                                output_size=(orig_w, orig_h),
                                anchor_level_ranges=self._cfg.get("level_ranges"),
                            )
                            xai_status = cam_res.status
                            xai_heatmap_bytes = cam_res.heatmap_png_bytes
                            xai_meta = {
                                "xai_target": cam_res.target_mode,
                                "xai_explained_count": cam_res.explained_count,
                                "xai_active_layers": cam_res.active_layers or [],
                                "xai_source_view": "unflipped_original",
                            }
                            if cam_res.error:
                                xai_meta["xai_note"] = cam_res.error
                        except Exception as xai_exc:
                            xai_status = "failed"
                            xai_heatmap_bytes = None
                            xai_meta = {"xai_target": gradcam_target, "xai_note": str(xai_exc)}

                    # Explicitly drop graph references before leaving the lock
                    saved_activations.clear()
                    del saved_activations, obj_orig, cls_orig, box_orig
                else:
                    if enable_gradcam and gradcam_target_error is not None:
                        xai_method = "gradcam"
                        xai_status = "failed"
                        xai_meta = {"xai_note": gradcam_target_error}

                    with torch.no_grad():
                        if tta_hflip:
                            flipped = torch.flip(tensor, dims=[-1])
                            batch = torch.cat([tensor, flipped], dim=0)
                            obj, cls_logits, box_deltas = self._model(batch)
                            b1, s1, c1, _ = self._decode_candidates(
                                obj[0:1], cls_logits[0:1], box_deltas[0:1], img_size, pre_thresh, False
                            )
                            b2, s2, c2, _ = self._decode_candidates(
                                obj[1:2], cls_logits[1:2], box_deltas[1:2], img_size, pre_thresh, True
                            )
                            b1, s1, c1, _ = _apply_nms(b1, s1, c1, nms_thresh, "greedy", soft_nms_sigma, soft_floor)
                            b2, s2, c2, _ = _apply_nms(b2, s2, c2, nms_thresh, "greedy", soft_nms_sigma, soft_floor)
                            boxes_np, scores_np, classes_np = _merge_boxes_wbf(
                                np.concatenate([b1, b2], axis=0),
                                np.concatenate([s1, s2], axis=0),
                                np.concatenate([c1, c2], axis=0),
                                n_views=2,
                                iou_threshold=0.55,
                            )
                        else:
                            obj, cls_logits, box_deltas = self._model(tensor)
                            boxes_np, scores_np, classes_np, _ = self._decode_candidates(
                                obj, cls_logits, box_deltas, img_size, pre_thresh, False
                            )

                    boxes_out, scores_out, classes_out, _ = _apply_nms(
                        boxes_np, scores_np, classes_np, nms_thresh, nms_mode, soft_nms_sigma, soft_floor
                    )
                    if per_class_thresh is not None and len(boxes_out) > 0:
                        thr_arr = np.asarray(per_class_thresh, dtype=np.float32)
                        keep = scores_out >= thr_arr[classes_out]
                        boxes_out = boxes_out[keep]
                        scores_out = scores_out[keep]
                        classes_out = classes_out[keep]
                    elif len(boxes_out) > 0:
                        keep = scores_out >= obj_thresh
                        boxes_out = boxes_out[keep]
                        scores_out = scores_out[keep]
                        classes_out = classes_out[keep]

                    if len(boxes_out) > 100:
                        boxes_out = boxes_out[:100]
                        scores_out = scores_out[:100]
                        classes_out = classes_out[:100]

            scale_x = float(orig_w) / float(img_size)
            scale_y = float(orig_h) / float(img_size)
            detections: list[RawDetection] = []
            for box, score, cls_idx in zip(boxes_out, scores_out, classes_out):
                bx1, by1, bx2, by2 = [float(v) for v in box]
                ox1 = max(0.0, min(float(orig_w), bx1 * scale_x))
                oy1 = max(0.0, min(float(orig_h), by1 * scale_y))
                ox2 = max(0.0, min(float(orig_w), bx2 * scale_x))
                oy2 = max(0.0, min(float(orig_h), by2 * scale_y))
                cid = int(cls_idx)
                detections.append(
                    RawDetection(
                        class_id=cid,
                        class_name=self.classes[cid],
                        confidence=float(score),
                        bbox=[ox1, oy1, ox2, oy2],
                        bbox_model_space=[bx1, by1, bx2, by2],
                    )
                )

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            meta: dict[str, Any] = {
                "model_input_size": [img_size, img_size],
                "nms_mode": nms_mode,
                "tta_hflip": tta_hflip,
                "per_class_thresholds_used": per_class_thresh is not None,
                "epoch": self._cfg.get("epoch"),
                "is_ema": self._cfg.get("is_ema"),
            }
            meta.update(xai_meta)
            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="success",
                latency_ms=latency_ms,
                detections=detections,
                xai_method=xai_method,
                xai_status=xai_status,
                xai_heatmap_png_bytes=xai_heatmap_bytes,
                meta=meta,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="error",
                error=str(exc),
                latency_ms=latency_ms,
            )
