"""Unit and integration tests for Grad-CAM explainability (XAI)."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from app.ml.adapters.resnet_fpn_adapter import ResNetFPNDetectorAdapter  # noqa: E402
from app.ml.xai.gradcam import (  # noqa: E402
    DetectionTarget,
    FPNGradCAMHook,
    compute_detection_objective,
    compute_fpn_gradcam,
    normalize_cam,
    render_gradcam_rgba_png,
    validate_gradcam_target,
)


class _TinyFPN(nn.Module):
    """Minimal multi-scale mock model matching ResNetFPNDetector layer names."""

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.smooth_p3 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.smooth_p4 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.smooth_p5 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.obj_p3 = nn.Conv2d(4, 1, kernel_size=1)
        self.cls_p3 = nn.Conv2d(4, num_classes, kernel_size=1)
        self.obj_p4 = nn.Conv2d(4, 1, kernel_size=1)
        self.cls_p4 = nn.Conv2d(4, num_classes, kernel_size=1)
        self.obj_p5 = nn.Conv2d(4, 1, kernel_size=1)
        self.cls_p5 = nn.Conv2d(4, num_classes, kernel_size=1)
        self.num_classes = num_classes

    def forward(self, x):
        f3 = torch.relu(self.smooth_p3(x))
        f4 = torch.relu(self.smooth_p4(nn.functional.avg_pool2d(x, 2)))
        f5 = torch.relu(self.smooth_p5(nn.functional.avg_pool2d(x, 4)))

        objs, clss = [], []
        for feat, oh, ch in (
            (f3, self.obj_p3, self.cls_p3),
            (f4, self.obj_p4, self.cls_p4),
            (f5, self.obj_p5, self.cls_p5),
        ):
            b = feat.size(0)
            objs.append(oh(feat).permute(0, 2, 3, 1).contiguous().view(b, -1))
            clss.append(ch(feat).permute(0, 2, 3, 1).contiguous().view(b, -1, self.num_classes))
        return torch.cat(objs, dim=1), torch.cat(clss, dim=1)


def test_validate_gradcam_target():
    assert validate_gradcam_target("top_detection") == "top_detection"
    assert validate_gradcam_target("ALL_DETECTIONS") == "all_detections"
    with pytest.raises(ValueError):
        validate_gradcam_target("invalid_mode")


def test_normalize_and_rgba_png_generation():
    raw = np.array([[np.nan, -1.0], [0.0, 2.0]], dtype=np.float32)
    norm = normalize_cam(raw)
    assert norm.shape == (2, 2)
    assert float(norm.min()) == 0.0
    assert float(norm.max()) == 1.0
    assert np.isfinite(norm).all()

    png_bytes = render_gradcam_rgba_png(norm, (64, 48))
    img = Image.open(io.BytesIO(png_bytes))
    assert img.mode == "RGBA"
    assert img.size == (64, 48)
    arr = np.asarray(img)
    assert arr[0, 0, 3] == 0  # transparent at zero activation
    assert arr[-1, -1, 3] > 180  # visible at peak activation


def test_top_vs_all_detection_targets_and_cleanup():
    torch.manual_seed(0)
    model = _TinyFPN()
    model.eval()
    x = torch.randn(1, 3, 8, 8)

    layer_names = ("smooth_p3", "smooth_p4", "smooth_p5")
    # P3: 8*8=64 anchors [0,64), P4: 4*4=16 [64,80), P5: 2*2=4 [80,84)
    ranges = [(0, 64), (64, 80), (80, 84)]
    targets = [
        DetectionTarget(anchor_idx=5, class_id=1, score=0.9),   # P3
        DetectionTarget(anchor_idx=68, class_id=2, score=0.7),  # P4
    ]

    # Top detection uses only anchor 5 (P3)
    with FPNGradCAMHook(model, layer_names) as hook:
        with torch.enable_grad():
            obj, cls = model(x)
        obj_top, sel_top = compute_detection_objective(obj, cls, targets, "top_detection")
        assert len(sel_top) == 1 and sel_top[0].anchor_idx == 5
        res_top = compute_fpn_gradcam(
            obj, cls, hook.activations, layer_names, targets, "top_detection", (50, 40), ranges
        )
    assert res_top.status == "ok"
    assert res_top.explained_count == 1
    assert res_top.heatmap_png_bytes is not None
    assert Image.open(io.BytesIO(res_top.heatmap_png_bytes)).size == (50, 40)
    assert Image.open(io.BytesIO(res_top.heatmap_png_bytes)).mode == "RGBA"
    # Verify hooks removed and parameter grads never accumulated
    assert len(hook._handles) == 0
    assert all(p.grad is None for p in model.parameters())

    # All detections uses both anchors (P3 + P4)
    with FPNGradCAMHook(model, layer_names) as hook:
        with torch.enable_grad():
            obj, cls = model(x)
        res_all = compute_fpn_gradcam(
            obj, cls, hook.activations, layer_names, targets, "all_detections", (50, 40), ranges
        )
    assert res_all.status == "ok"
    assert res_all.explained_count == 2
    assert res_all.heatmap_png_bytes is not None
    assert all(p.grad is None for p in model.parameters())


def test_empty_detections_and_invalid_gradients():
    model = _TinyFPN()
    model.eval()
    x = torch.randn(1, 3, 8, 8)
    layer_names = ("smooth_p3", "smooth_p4", "smooth_p5")

    with FPNGradCAMHook(model, layer_names) as hook:
        with torch.enable_grad():
            obj, cls = model(x)
        empty = compute_fpn_gradcam(obj, cls, hook.activations, layer_names, [], "top_detection")
    assert empty.status == "not_available"
    assert empty.heatmap_png_bytes is None

    # Objective with no grad (from torch.no_grad)
    with FPNGradCAMHook(model, layer_names) as hook:
        with torch.no_grad():
            obj, cls = model(x)
        no_grad = compute_fpn_gradcam(
            obj,
            cls,
            hook.activations,
            layer_names,
            [DetectionTarget(anchor_idx=0, class_id=0, score=0.8)],
            "top_detection",
        )
    assert no_grad.status == "failed"
    assert no_grad.heatmap_png_bytes is None

    # NaN activations / invalid gradients
    with FPNGradCAMHook(model, layer_names) as hook:
        with torch.enable_grad():
            obj, cls = model(x)
        bad_acts = {k: torch.full_like(v, float("nan")).requires_grad_(True) for k, v in hook.activations.items()}
        bad_res = compute_fpn_gradcam(
            obj,
            cls,
            bad_acts,
            layer_names,
            [DetectionTarget(anchor_idx=0, class_id=0, score=0.8)],
            "top_detection",
        )
    assert bad_res.status == "failed"
    assert bad_res.heatmap_png_bytes is None


def test_zero_cam_handled_gracefully():
    arr = np.zeros((16, 16), dtype=np.float32)
    assert float(normalize_cam(arr).max()) == 0.0
    png = render_gradcam_rgba_png(arr, (32, 32))
    img = Image.open(io.BytesIO(png))
    assert img.mode == "RGBA" and img.size == (32, 32)
    assert np.asarray(img)[..., 3].max() == 0


def _load_real_adapter(model_id: str, ckpt_rel: str, **extra_params) -> ResNetFPNDetectorAdapter:
    entry = {
        "model_id": model_id,
        "display_name": model_id,
        "family": "supervised_detection",
        "version": "test",
        "classes": [
            "crazing",
            "inclusion",
            "patches",
            "pitted_surface",
            "rolled-in_scale",
            "scratches",
        ],
        "params": {"checkpoint_rel": ckpt_rel, **extra_params},
    }
    adapter = ResNetFPNDetectorAdapter(entry)
    adapter.load()
    return adapter


@pytest.mark.parametrize(
    "model_id,ckpt_rel,extra",
    [
        ("p4_d2_rot50", "models/p4_d2_rot50_best.pt", {"thresholds_rel": "models/inference_phase4.json", "default_tta_hflip": False}),
        ("p4_e2_prob50_ema", "models/p4_e2_prob50_ema_best.pt", {"default_nms_mode": "soft_gaussian", "default_tta_hflip": True}),
    ],
)
def test_real_models_gradcam_integration(tmp_path: Path, model_id: str, ckpt_rel: str, extra: dict):
    ckpt_path = Path(__file__).resolve().parents[1] / ckpt_rel
    if not ckpt_path.is_file():
        pytest.skip(f"Checkpoint not available: {ckpt_path}")

    adapter = _load_real_adapter(model_id, ckpt_rel, **extra)
    assert adapter.ready
    assert adapter.capabilities().gradcam is True
    schema = adapter.params_schema()
    assert schema["enable_gradcam"].default is False
    assert schema["gradcam_target"].default == "top_detection"

    sample_imgs = list(Path(r"C:\Users\ASUS\Desktop\neu_det_yolo").rglob("scratches_241.jpg"))
    if sample_imgs:
        img_path = sample_imgs[0]
        with Image.open(img_path) as im:
            expected_size = im.size
    else:
        img_path = tmp_path / "blank.png"
        Image.new("RGB", (200, 200), (140, 140, 140)).save(img_path)
        expected_size = (200, 200)

    # Disabled Grad-CAM: zero hooks, no XAI output
    with patch("app.ml.adapters.resnet_fpn_adapter.FPNGradCAMHook") as mock_hook:
        res_off = adapter.predict(img_path, expected_size, {"enable_gradcam": False})
    mock_hook.assert_not_called()
    assert res_off.status == "success"
    assert res_off.xai_method is None
    assert res_off.xai_heatmap_png_bytes is None

    # Enabled Grad-CAM (top & all) preserves detections and produces RGBA PNG
    for mode in ("top_detection", "all_detections"):
        res_on = adapter.predict(
            img_path,
            expected_size,
            {"enable_gradcam": True, "gradcam_target": mode},
        )
        assert res_on.status == "success"
        assert res_on.xai_method == "gradcam"
        assert len(res_on.detections) == len(res_off.detections)
        if len(res_on.detections) > 0:
            assert res_on.xai_status == "ok"
            assert res_on.xai_heatmap_png_bytes is not None
            hm = Image.open(io.BytesIO(res_on.xai_heatmap_png_bytes))
            assert hm.mode == "RGBA"
            assert hm.size == expected_size
            assert res_on.meta["xai_source_view"] == "unflipped_original"
        else:
            assert res_on.xai_status == "not_available"

    # Invalid gradcam_target fails gracefully without breaking detection
    res_bad = adapter.predict(
        img_path,
        expected_size,
        {"enable_gradcam": True, "gradcam_target": "bogus_target"},
    )
    assert res_bad.status == "success"
    assert len(res_bad.detections) == len(res_off.detections)
    assert res_bad.xai_status == "failed"
    assert res_bad.xai_heatmap_png_bytes is None
