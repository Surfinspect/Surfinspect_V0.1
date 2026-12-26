# Grad-CAM Explainable AI (XAI)

SurfInspect V0.1 provides optional Grad-CAM visual explanations for its supervised ResNet-34 + FPN defect detectors.

## Supported Models

| Model ID | Architecture | Grad-CAM Supported |
| :--- | :--- | :---: |
| `p4_d2_rot50` | ResNet-34 + 3-level FPN (`smooth_p3`, `smooth_p4`, `smooth_p5`) | Yes |
| `p4_e2_prob50_ema` | ResNet-34 + 3-level FPN (EMA weights) | Yes |
| `model_b1_autoencoder` | Convolutional Autoencoder | No (pixel-level reconstruction error heatmap is already direct spatial localization) |

## Architecture

- Core utility: `backend/app/ml/xai/gradcam.py` (PyTorch, NumPy, and Pillow only).
- Target layers: `smooth_p3` (stride 8, `40×40`), `smooth_p4` (stride 16, `20×20`), and `smooth_p5` (stride 32, `10×10`).
- Adapter integration: `backend/app/ml/adapters/resnet_fpn_adapter.py` declares `ModelCapabilities.gradcam = True` and populates the existing `RawModelResult` fields (`xai_method`, `xai_status`, `xai_heatmap_png_bytes`).
- Gradient computation uses forward hooks and `torch.autograd.grad(..., retain_graph=False, allow_unused=True)` inside `torch.enable_grad()` so model parameters never accumulate gradients and hooks/graphs are always cleaned up.
- Uses the exact detector score formulation:
  $$\text{score}(a, c) = \sigma(\text{objectness}_a) \cdot \text{softmax}(\text{class\_logits}_a)_c$$
- Applies per-level Global Average Pooling of gradients, weighted activation sum, ReLU, bilinear upsampling to original `(width, height)`, safe `[0, 1]` normalization, and transparent RGBA PNG rendering.
- When `tta_hflip=True`, Grad-CAM runs only on the **unflipped original view** (single gradient-enabled pass) and matches kept WBF-fused detections back to their best unflipped anchor index so spatial alignment with the original image is exact.

## Configuration Parameters

Exposed dynamically via each model's `params_schema()` on the **New inspection** page and accepted in `/api/v1/inspect/single` and `/api/v1/inspect/batch` `params`:

| Parameter | Type | Default | Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `enable_gradcam` | `bool` | `false` | `true` / `false` | Disabled by default for zero overhead during normal inference. |
| `gradcam_target` | `select` | `top_detection` | `top_detection`, `all_detections` | Selects which kept detection(s) define the scalar gradient objective. |

## Explanation Modes

- **`top_detection`**: Differentiates only the highest-confidence kept detection's score with respect to its active FPN feature map. Best for inspecting why the strongest defect alert fired.
- **`all_detections`**: Aggregates the individual detection scores of all retained detections into a single scalar sum (`sum(score(a_i, c_i))`), then computes one backward pass across active FPN levels weighted proportionally to each level's score contribution. Best for seeing all regions supporting the image's reported defects at once.

## Using the Feature

1. Open **New inspection** and select `p4_d2_rot50` and/or `p4_e2_prob50_ema`.
2. In **Run configuration**, enable **Enable Grad-CAM explainability**.
3. Choose **Grad-CAM target** (`top_detection` or `all_detections`).
4. Run the inspection. On the **Results** page, toggle **Grad-CAM** in the canvas toolbar to overlay the heatmap alongside bounding boxes and labels.

## Limitations

- Grad-CAM visualizes **model sensitivity/attention** associated with the selected prediction score. It **does not prove causal reasoning** or guarantee pixel-exact defect localization accuracy.
- Spatial resolution is bounded by the active FPN feature maps (`40×40` on `P3`, `20×20` on `P4`, `10×10` on `P5`) before bilinear upsampling.
- For `tta_hflip=True`, detections come from WBF fusion across original and flipped views, while the Grad-CAM gradient is computed on the unflipped view via best-IoU anchor matching.
- No explanation is generated (`xai_status="not_available"`) when no detections pass thresholding or when the post-ReLU heatmap is identically zero.
