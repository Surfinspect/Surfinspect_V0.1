"""Reusable Grad-CAM explainability utility for multi-scale FPN detectors.

Uses forward hooks on selected intermediate layers (e.g. ``smooth_p3``,
``smooth_p4``, ``smooth_p5``) and ``torch.autograd.grad`` with respect to
explicit scalar detection score objectives so model parameters never accumulate
gradients. Uses only PyTorch, NumPy, and Pillow.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Sequence

import numpy as np

VALID_GRADCAM_TARGETS = ("top_detection", "all_detections")


@dataclass(frozen=True)
class DetectionTarget:
    """Identifies one predicted anchor/class to explain."""

    anchor_idx: int
    class_id: int
    score: float


@dataclass
class GradCAMResult:
    """Output of a single Grad-CAM computation."""

    status: str  # "ok" | "not_available" | "failed"
    heatmap_png_bytes: bytes | None = None
    target_mode: str = "top_detection"
    explained_count: int = 0
    active_layers: list[str] | None = None
    error: str | None = None


def validate_gradcam_target(target_mode: str) -> str:
    """Validate and normalize ``gradcam_target`` mode string."""
    mode = str(target_mode).strip().lower()
    if mode not in VALID_GRADCAM_TARGETS:
        raise ValueError(
            f"Unsupported gradcam_target={target_mode!r}; choose one of {VALID_GRADCAM_TARGETS}"
        )
    return mode


def normalize_cam(cam: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Clamp NaN/Inf/negatives safely and normalize a 2D map into [0, 1]."""
    arr = np.asarray(cam, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.maximum(arr, 0.0)
    max_val = float(arr.max()) if arr.size > 0 else 0.0
    if max_val <= eps:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / max_val, 0.0, 1.0).astype(np.float32)


def render_gradcam_rgba_png(cam: np.ndarray, target_size: tuple[int, int]) -> bytes:
    """Convert a normalized [0, 1] 2D heatmap into a transparent RGBA PNG overlay.

    ``target_size`` is ``(width, height)`` in original image pixels.
    """
    from PIL import Image

    norm = normalize_cam(cam)
    h, w = norm.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # 5-stop jet/turbo-inspired transparency ramp (low activation -> transparent)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    r_pts = np.array([0, 30, 250, 255, 220], dtype=np.float32)
    g_pts = np.array([40, 144, 210, 110, 20], dtype=np.float32)
    b_pts = np.array([180, 255, 40, 15, 20], dtype=np.float32)
    a_pts = np.array([0, 65, 135, 190, 225], dtype=np.float32)

    flat = norm.reshape(-1)
    rgba[..., 0] = np.interp(flat, stops, r_pts).reshape(h, w).astype(np.uint8)
    rgba[..., 1] = np.interp(flat, stops, g_pts).reshape(h, w).astype(np.uint8)
    rgba[..., 2] = np.interp(flat, stops, b_pts).reshape(h, w).astype(np.uint8)
    rgba[..., 3] = np.interp(flat, stops, a_pts).reshape(h, w).astype(np.uint8)

    img = Image.fromarray(rgba, mode="RGBA")
    if img.size != target_size:
        img = img.resize(target_size, Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FPNGradCAMHook:
    """Context manager capturing intermediate FPN feature maps for one forward pass."""

    def __init__(self, model, layer_names: Sequence[str]):
        self.model = model
        self.layer_names = list(layer_names)
        self.activations: dict[str, object] = {}
        self._handles: list = []

    def _make_hook(self, name: str):
        def _hook(_module, _inputs, output):
            self.activations[name] = output

        return _hook

    def __enter__(self) -> "FPNGradCAMHook":
        self.activations.clear()
        for name in self.layer_names:
            module = getattr(self.model, name, None)
            if module is None:
                raise AttributeError(f"Model has no target layer {name!r}")
            self._handles.append(module.register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.activations.clear()


def compute_detection_objective(
    objectness,
    class_logits,
    targets: Sequence[DetectionTarget],
    target_mode: str,
):
    """Build scalar objective from the actual detection score formula.

    Matches ``ResNetFPNDetectorAdapter._decode_candidates`` exactly:
    ``sigmoid(objectness)[0, anchor_idx] * softmax(class_logits[0, anchor_idx])[class_id]``.
    """
    import torch

    mode = validate_gradcam_target(target_mode)
    if not targets:
        return None, []

    selected = [targets[0]] if mode == "top_detection" else list(targets)
    obj_scores = torch.sigmoid(objectness)[0]
    class_probs = torch.softmax(class_logits[0], dim=-1)

    score_terms = []
    for t in selected:
        if not (0 <= t.anchor_idx < obj_scores.shape[0]):
            continue
        if not (0 <= t.class_id < class_probs.shape[1]):
            continue
        score_terms.append(obj_scores[t.anchor_idx] * class_probs[t.anchor_idx, t.class_id])

    if not score_terms:
        return None, []

    objective = torch.stack(score_terms).sum()
    return objective, selected


def compute_fpn_gradcam(
    objectness,
    class_logits,
    activations: dict[str, object],
    layer_names: Sequence[str],
    targets: Sequence[DetectionTarget],
    target_mode: str = "top_detection",
    output_size: tuple[int, int] = (320, 320),
    anchor_level_ranges: Sequence[tuple[int, int]] | None = None,
) -> GradCAMResult:
    """Compute a fused multi-scale Grad-CAM RGBA PNG from captured FPN activations.

    Uses ``torch.autograd.grad(..., allow_unused=True)`` so gradients are never
    accumulated on model weights, and gracefully handles missing/invalid/NaN/zero
    gradients or empty detections.
    """
    import torch
    import torch.nn.functional as F

    try:
        mode = validate_gradcam_target(target_mode)
    except ValueError as exc:
        return GradCAMResult(status="failed", target_mode=str(target_mode), error=str(exc))

    if not targets:
        return GradCAMResult(status="not_available", target_mode=mode, explained_count=0)

    objective, selected = compute_detection_objective(objectness, class_logits, targets, mode)
    if objective is None or not selected:
        return GradCAMResult(status="not_available", target_mode=mode, explained_count=0)

    if not getattr(objective, "requires_grad", False):
        return GradCAMResult(
            status="failed",
            target_mode=mode,
            explained_count=len(selected),
            error="Detection objective does not require gradients.",
        )

    ordered_names = [name for name in layer_names if name in activations]
    if not ordered_names:
        return GradCAMResult(
            status="failed",
            target_mode=mode,
            explained_count=len(selected),
            error="No target layer activations were captured.",
        )

    # Determine per-level target score weights so multiple active FPN levels combine proportionally
    level_weights = [1.0] * len(ordered_names)
    if anchor_level_ranges is not None and len(anchor_level_ranges) == len(ordered_names):
        weights_raw = [0.0] * len(ordered_names)
        for t in selected:
            for idx, (start, end) in enumerate(anchor_level_ranges):
                if start <= t.anchor_idx < end:
                    weights_raw[idx] += max(float(t.score), 1e-6)
                    break
        if sum(weights_raw) > 0.0:
            level_weights = weights_raw

    feat_tensors = [activations[name] for name in ordered_names]
    try:
        grads = torch.autograd.grad(
            objective,
            feat_tensors,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
    except RuntimeError as exc:
        return GradCAMResult(
            status="failed",
            target_mode=mode,
            explained_count=len(selected),
            error=f"Grad-CAM gradient computation failed: {exc}",
        )

    out_w, out_h = int(output_size[0]), int(output_size[1])
    fused_cam = np.zeros((out_h, out_w), dtype=np.float32)
    active_layers: list[str] = []
    saw_valid_grad = False

    for name, feat, grad, weight in zip(ordered_names, feat_tensors, grads, level_weights):
        if grad is None or weight <= 0.0:
            continue
        if grad.numel() == 0 or feat.numel() == 0:
            continue
        if not torch.isfinite(grad).all() or not torch.isfinite(feat).all():
            continue

        # Standard Grad-CAM: GAP over spatial dimensions -> channel weights -> ReLU(sum w_k * A_k)
        with torch.no_grad():
            channel_weights = grad[0].float().mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
            cam_t = torch.sum(channel_weights * feat[0].float(), dim=0, keepdim=True).unsqueeze(0)
            cam_t = F.relu(cam_t)
            if not torch.isfinite(cam_t).all():
                continue

            saw_valid_grad = True
            cam_up = F.interpolate(
                cam_t,
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            cam_np = normalize_cam(cam_up.cpu().numpy())
            if float(cam_np.max()) > 0.0:
                fused_cam += cam_np * float(weight)
                active_layers.append(name)

    if not saw_valid_grad:
        return GradCAMResult(
            status="failed",
            target_mode=mode,
            explained_count=len(selected),
            error="No valid finite gradients were produced for target layers.",
        )

    fused_norm = normalize_cam(fused_cam)
    if float(fused_norm.max()) <= 0.0:
        return GradCAMResult(
            status="not_available",
            target_mode=mode,
            explained_count=len(selected),
            active_layers=active_layers,
            error="Grad-CAM map was zero after ReLU.",
        )

    png_bytes = render_gradcam_rgba_png(fused_norm, (out_w, out_h))
    return GradCAMResult(
        status="ok",
        heatmap_png_bytes=png_bytes,
        target_mode=mode,
        explained_count=len(selected),
        active_layers=active_layers,
    )
