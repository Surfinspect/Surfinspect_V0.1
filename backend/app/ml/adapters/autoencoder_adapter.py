"""Self-contained PyTorch adapter for the SurfInspect convolutional autoencoder.

Loads ``autoencoder_best.pt`` (and optional sidecar calibration JSON) directly
from ``backend/models/`` using only PyTorch, NumPy, and Pillow — no OpenCV,
Matplotlib, or external repository dependency required. Produces a calibrated
``tile_error_p99`` anomaly score and a transparent RGBA heatmap overlay aligned
pixel-for-pixel with the original image.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import BACKEND_ROOT, get_settings
from app.ml.base import BaseModelAdapter, RawModelResult
from app.schemas.common import ModelCapabilities, ParamFieldSchema

SATURATED_VALUE = 255
BLACK_VALUE = 0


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


def _tile_coords(height: int, width: int, tile_size: int, stride: int) -> list[tuple[int, int]]:
    if height < tile_size or width < tile_size:
        return []
    ys = list(range(0, height - tile_size + 1, stride))
    xs = list(range(0, width - tile_size + 1, stride))
    if ys[-1] != height - tile_size:
        ys.append(height - tile_size)
    if xs[-1] != width - tile_size:
        xs.append(width - tile_size)
    return [(y, x) for y in ys for x in xs]


def _build_autoencoder(in_channels: int, base_channels: int, latent_dim: int):
    import torch.nn as nn

    def _down_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def _up_block(in_ch: int, out_ch: int, *, activate: bool = True) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
        ]
        if activate:
            layers += [nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    class ConvAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            c1 = int(base_channels)
            c2 = c1 * 2
            c3 = c1 * 4
            c4 = int(latent_dim)
            self.encoder = nn.Sequential(
                _down_block(int(in_channels), c1),
                _down_block(c1, c2),
                _down_block(c2, c3),
                _down_block(c3, c4),
            )
            self.decoder = nn.Sequential(
                _up_block(c4, c3),
                _up_block(c3, c2),
                _up_block(c2, c1),
                _up_block(c1, int(in_channels), activate=False),
                nn.Sigmoid(),
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return ConvAutoencoder()


def _render_heatmap_rgba_png(error_map, vmax: float, target_size: tuple[int, int]) -> bytes:
    """Render a transparent inferno/magma-like RGBA overlay PNG at ``target_size`` (w, h)."""
    import numpy as np
    from PIL import Image

    h, w = error_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = np.isfinite(error_map)
    if valid.any():
        norm = np.zeros((h, w), dtype=np.float32)
        scale = max(float(vmax), 1e-8)
        norm[valid] = np.clip(error_map[valid] / scale, 0.0, 1.0)

        # 5-stop magma-like LUT (0 -> dark purple, 1 -> bright yellow)
        stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        r_pts = np.array([15, 95, 195, 245, 252], dtype=np.float32)
        g_pts = np.array([12, 24, 60, 155, 238], dtype=np.float32)
        b_pts = np.array([45, 130, 120, 75, 130], dtype=np.float32)
        a_pts = np.array([0, 95, 165, 210, 235], dtype=np.float32)

        vals = norm[valid]
        rgba[valid, 0] = np.interp(vals, stops, r_pts).astype(np.uint8)
        rgba[valid, 1] = np.interp(vals, stops, g_pts).astype(np.uint8)
        rgba[valid, 2] = np.interp(vals, stops, b_pts).astype(np.uint8)
        rgba[valid, 3] = np.interp(vals, stops, a_pts).astype(np.uint8)

    img = Image.fromarray(rgba, mode="RGBA")
    if img.size != target_size:
        img = img.resize(target_size, Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class ConvAutoencoderAdapter(BaseModelAdapter):
    """Unsupervised reconstruction-error anomaly detector adapter."""

    def __init__(self, entry: dict[str, Any]):
        super().__init__(entry)
        self._model = None
        self._torch_device = None
        self._config: dict[str, Any] = {}
        self._calibration: dict[str, Any] = {}
        self._vmax: float = 0.01
        self._default_threshold: float | None = None
        self._lock = threading.Lock()

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            anomaly_score=True,
            anomaly_heatmap=True,
        )

    def params_schema(self) -> dict[str, ParamFieldSchema]:
        default_thr = (
            round(self._default_threshold, 6)
            if self._default_threshold is not None
            else 0.002745
        )
        return {
            "anomaly_threshold": ParamFieldSchema(
                type="float",
                label="Anomaly threshold (p99 MSE)",
                default=default_thr,
                min=0.0001,
                max=0.1,
                step=0.0005,
                description="Calibrated clean-validation tile_error_p99 threshold for flagging anomalies.",
            ),
            "keep_all_tiles": ParamFieldSchema(
                type="bool",
                label="Score all tiles (ignore dark/saturated mask)",
                default=False,
                description="Include tiles that exceed the training invalid-pixel threshold.",
            ),
        }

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

        try:
            import numpy  # noqa: F401
            import torch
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
            if not isinstance(payload, dict) or "model" not in payload or "config" not in payload:
                raise ValueError("Checkpoint must contain 'model' and 'config' keys.")

            config = payload["config"]
            model_cfg = config["model"]
            calibration = dict(payload.get("calibration") or {})

            cal_path = _resolve_backend_path(
                self.params_config.get("calibration_rel"),
                self.params_config.get("calibration_env"),
            )
            if cal_path is not None and cal_path.is_file():
                try:
                    sidecar = json.loads(cal_path.read_text(encoding="utf-8"))
                    if isinstance(sidecar, dict):
                        calibration = {**calibration, **sidecar}
                except Exception:
                    pass

            if "vmax_default" not in calibration:
                raise ValueError("Autoencoder calibration is missing 'vmax_default'.")

            model = _build_autoencoder(
                in_channels=int(model_cfg["in_channels"]),
                base_channels=int(model_cfg["base_channels"]),
                latent_dim=int(model_cfg["latent_dim"]),
            ).to(device)
            model.load_state_dict(payload["model"], strict=True)
            model.eval()

            self._model = model
            self._torch_device = device
            self._config = config
            self._calibration = calibration
            self._vmax = float(calibration["vmax_default"])
            thr = calibration.get("tile_error_p99")
            self._default_threshold = float(thr) if thr is not None else None
            self.device = str(device)
            self.ready = True
            self.unavailable_reason = None
        except Exception as exc:
            self._model = None
            self.ready = False
            self.unavailable_reason = str(exc)

    def _preprocess_tile(self, raw_patch, data_cfg: dict[str, Any]):
        import numpy as np
        from PIL import Image, ImageFilter

        mask = ((raw_patch != SATURATED_VALUE) & (raw_patch != BLACK_VALUE)).astype(np.uint8)
        patch = raw_patch
        if data_cfg.get("denoise"):
            patch = np.asarray(
                Image.fromarray(patch, mode="L").filter(ImageFilter.MedianFilter(3)),
                dtype=np.uint8,
            )
        norm_mode = data_cfg.get("local_normalization", "none")
        if norm_mode in (None, "", "none"):
            float_patch = patch.astype(np.float32) / 255.0
        elif norm_mode == "gaussian":
            sigma = float(data_cfg.get("gaussian_sigma", 32.0))
            blurred = np.asarray(
                Image.fromarray(patch, mode="L").filter(ImageFilter.GaussianBlur(radius=sigma)),
                dtype=np.float32,
            )
            float_patch = np.clip(0.5 + (patch.astype(np.float32) - blurred) / 255.0, 0.0, 1.0).astype(
                np.float32
            )
        else:
            raise ValueError(f"Unsupported local_normalization: {norm_mode!r}")
        return float_patch, mask

    def predict(
        self,
        image_path: Path,
        image_size: tuple[int, int],
        params: dict[str, Any],
    ) -> RawModelResult:
        if not self.ready or self._model is None or self._torch_device is None:
            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="error",
                error=self.unavailable_reason or "Autoencoder model is not loaded.",
            )

        import numpy as np
        import torch
        from PIL import Image

        t0 = time.perf_counter()
        data_cfg = self._config["data"]
        tile_size = int(data_cfg["image_size"])
        stride = int(params.get("tile_stride") or data_cfg["tile_stride"])
        masking = bool(data_cfg["masking"])
        max_invalid = float(data_cfg["max_invalid_fraction"])
        keep_all_tiles = bool(params.get("keep_all_tiles", False))
        threshold = (
            float(params["anomaly_threshold"])
            if params.get("anomaly_threshold") is not None
            else self._default_threshold
        )

        try:
            with Image.open(image_path) as raw_img:
                gray_img = raw_img.convert("L")
                orig_w, orig_h = gray_img.size

            if min(orig_w, orig_h) < tile_size:
                scale = float(tile_size) / float(min(orig_w, orig_h))
                new_w = max(tile_size, round(orig_w * scale))
                new_h = max(tile_size, round(orig_h * scale))
                gray_img = gray_img.resize((new_w, new_h), Image.BICUBIC)

            gray = np.ascontiguousarray(np.asarray(gray_img, dtype=np.uint8))
            height, width = gray.shape
            coords = _tile_coords(height, width, tile_size, stride)

            error_sum = np.zeros((height, width), dtype=np.float32)
            coverage = np.zeros((height, width), dtype=np.float32)
            tiles_scored = 0
            tiles_dropped = 0

            with self._lock, torch.no_grad():
                for y, x in coords:
                    raw_patch = gray[y : y + tile_size, x : x + tile_size]
                    float_patch, mask = self._preprocess_tile(raw_patch, data_cfg)
                    if masking:
                        invalid_frac = 1.0 - float(mask.mean())
                        if not keep_all_tiles and invalid_frac > max_invalid:
                            tiles_dropped += 1
                            continue
                        weight = mask.astype(np.float32)
                    else:
                        weight = np.ones((tile_size, tile_size), dtype=np.float32)

                    tensor = torch.from_numpy(np.ascontiguousarray(float_patch)).unsqueeze(0).unsqueeze(0).to(
                        self._torch_device
                    )
                    x_hat = self._model(tensor)
                    tile_error = ((x_hat[0, 0] - tensor[0, 0]) ** 2).cpu().numpy().astype(np.float32)
                    error_sum[y : y + tile_size, x : x + tile_size] += tile_error * weight
                    coverage[y : y + tile_size, x : x + tile_size] += weight
                    tiles_scored += 1

            error_map = np.full((height, width), np.nan, dtype=np.float32)
            covered = coverage > 0
            np.divide(error_sum, coverage, out=error_map, where=covered)

            valid_vals = error_map[np.isfinite(error_map)]
            if valid_vals.size > 0:
                error_mean = float(valid_vals.mean())
                error_p99 = float(np.percentile(valid_vals, 99))
                error_max = float(valid_vals.max())
            else:
                error_mean = None
                error_p99 = None
                error_max = None

            is_anomalous = (
                error_p99 >= threshold if error_p99 is not None and threshold is not None else None
            )
            heatmap_bytes = _render_heatmap_rgba_png(error_map, self._vmax, (orig_w, orig_h))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            return RawModelResult(
                model_id=self.model_id,
                model_version=self.version,
                family=self.family,
                status="success",
                latency_ms=latency_ms,
                anomaly_score=error_p99,
                anomaly_threshold=threshold,
                is_anomalous=is_anomalous,
                anomaly_metric_name="tile_error_p99",
                heatmap_png_bytes=heatmap_bytes,
                meta={
                    "error_mean": error_mean,
                    "error_max": error_max,
                    "vmax": self._vmax,
                    "tiles_scored": tiles_scored,
                    "tiles_dropped": tiles_dropped,
                    "scored_pixels": int(np.count_nonzero(covered)),
                    "tile_size": tile_size,
                    "tile_stride": stride,
                    "is_panel_figure": False,
                },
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
