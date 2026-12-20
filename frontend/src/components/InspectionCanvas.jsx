import { useMemo, useState } from 'react'

const CLASS_COLORS = {
  crazing: '#ef4444',
  inclusion: '#38bdf8',
  patches: '#22c55e',
  pitted_surface: '#eab308',
  'rolled-in_scale': '#c084fc',
  scratches: '#fb923c',
}

function getBoxColor(det) {
  if (det.low_confidence) return '#f59e0b'
  return CLASS_COLORS[det.class_name] || '#38bdf8'
}

function SingleOverlay({
  image,
  showBoxes,
  showHeatmap,
  showMask,
  showXai,
  activeDetId,
  filterModelId = null,
}) {
  const width = Math.max(1, image.image_size?.width || 1)
  const height = Math.max(1, image.image_size?.height || 1)

  const outputs = useMemo(() => {
    const entries = Object.values(image.model_results || {})
    if (filterModelId) {
      return entries.filter((o) => o.model_id === filterModelId)
    }
    return entries
  }, [image.model_results, filterModelId])

  const detections = outputs.flatMap((o) =>
    (o.detections || []).map((d) => ({ ...d, _modelId: o.model_id })),
  )
  const heatmapOut = outputs.find(
    (o) => o.anomaly?.heatmap_url && !o.meta?.is_panel_figure,
  )
  const maskOut = outputs.find((o) => o.segmentation_mask_url)
  const xaiOut = outputs.find((o) => o.xai?.heatmap_url)
  const panelOut = outputs.find(
    (o) => o.anomaly?.heatmap_url && o.meta?.is_panel_figure,
  )

  if (panelOut && showHeatmap && outputs.length === 1) {
    return (
      <div className="stage-figure">
        <img src={panelOut.anomaly.heatmap_url} alt={`${image.filename} reconstruction panel`} />
      </div>
    )
  }

  return (
    <div className="stage-figure">
      <img src={image.original_image_url} alt={image.filename} />

      {showHeatmap && heatmapOut?.anomaly?.heatmap_url && (
        <img
          src={heatmapOut.anomaly.heatmap_url}
          alt="Anomaly residual heatmap"
          className="stage-overlay-img"
          style={{ opacity: 0.72 }}
        />
      )}

      {showMask && maskOut?.segmentation_mask_url && (
        <img
          src={maskOut.segmentation_mask_url}
          alt="Defect segmentation mask"
          className="stage-overlay-img"
          style={{ opacity: 0.55 }}
        />
      )}

      {showXai && xaiOut?.xai?.heatmap_url && (
        <img
          src={xaiOut.xai.heatmap_url}
          alt="Explainability heatmap"
          className="stage-overlay-img"
          style={{ opacity: 0.6 }}
        />
      )}

      {showBoxes && detections.length > 0 && (
        <svg
          className="stage-svg"
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="xMidYMid meet"
          aria-label="Predicted defect bounding boxes"
        >
          {detections.map((det) => {
            const [x1, y1, x2, y2] = det.bbox
            const w = Math.max(1, x2 - x1)
            const h = Math.max(1, y2 - y1)
            const color = getBoxColor(det)
            const key = `${det._modelId}-${det.id}`
            const isHighlighted = activeDetId === key
            const strokeW = Math.max(1.5, Math.min(width, height) * (isHighlighted ? 0.014 : 0.009))
            const fontSize = Math.max(9, Math.min(18, width * 0.042))
            const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`
            const labelY = Math.max(fontSize + 2, y1 - 3)

            return (
              <g key={key}>
                <rect
                  x={x1}
                  y={y1}
                  width={w}
                  height={h}
                  fill={isHighlighted ? `${color}33` : 'none'}
                  stroke={color}
                  strokeWidth={strokeW}
                />
                <rect
                  x={x1}
                  y={Math.max(0, labelY - fontSize - 2)}
                  width={Math.min(width - x1, label.length * fontSize * 0.6 + 8)}
                  height={fontSize + 4}
                  fill={color}
                  rx="2"
                />
                <text
                  x={x1 + 4}
                  y={labelY - 1}
                  fill="#0f172a"
                  fontSize={fontSize}
                  fontWeight="600"
                  fontFamily="IBM Plex Sans, sans-serif"
                >
                  {label}
                </text>
              </g>
            )
          })}
        </svg>
      )}
    </div>
  )
}

export default function InspectionCanvas({ image, activeDetId }) {
  const outputs = Object.values(image?.model_results || {})
  const hasBoxes = outputs.some((o) => (o.detections || []).length > 0)
  const hasHeatmap = outputs.some((o) => Boolean(o.anomaly?.heatmap_url))
  const hasMask = outputs.some((o) => Boolean(o.segmentation_mask_url))
  const hasXai = outputs.some((o) => Boolean(o.xai?.heatmap_url))

  const [showBoxes, setShowBoxes] = useState(true)
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [showMask, setShowMask] = useState(true)
  const [showXai, setShowXai] = useState(false)
  const [compareMode, setCompareMode] = useState(false)

  if (!image) {
    return (
      <div className="stage-wrap">
        <div className="stage-canvas" style={{ color: '#cbd2d9' }}>
          Select an image from the list to inspect its overlays.
        </div>
      </div>
    )
  }

  return (
    <div className="stage-wrap">
      <div className="stage-toolbar">
        <div className="stage-toggles">
          {hasBoxes && (
            <button
              type="button"
              className={`stage-toggle ${showBoxes ? 'active' : ''}`}
              onClick={() => setShowBoxes((v) => !v)}
            >
              Bounding boxes
            </button>
          )}
          {hasHeatmap && (
            <button
              type="button"
              className={`stage-toggle ${showHeatmap ? 'active' : ''}`}
              onClick={() => setShowHeatmap((v) => !v)}
            >
              Anomaly heatmap
            </button>
          )}
          {hasMask && (
            <button
              type="button"
              className={`stage-toggle ${showMask ? 'active' : ''}`}
              onClick={() => setShowMask((v) => !v)}
            >
              Segmentation mask
            </button>
          )}
          {hasXai && (
            <button
              type="button"
              className={`stage-toggle ${showXai ? 'active' : ''}`}
              onClick={() => setShowXai((v) => !v)}
            >
              Grad-CAM
            </button>
          )}
        </div>

        <div className="row">
          {outputs.length > 1 && (
            <button
              type="button"
              className={`stage-toggle ${compareMode ? 'active' : ''}`}
              onClick={() => setCompareMode((v) => !v)}
            >
              Side-by-side models
            </button>
          )}
          <span className="mono small" style={{ color: '#cbd2d9' }}>
            {image.image_size?.width}×{image.image_size?.height} px
          </span>
        </div>
      </div>

      <div className="stage-canvas">
        {compareMode && outputs.length > 1 ? (
          <div className="stage-canvas-grid">
            {outputs.map((out) => (
              <div key={out.model_id} className="stack-sm" style={{ alignItems: 'center' }}>
                <span className="mono small" style={{ color: '#e4e7eb' }}>
                  {out.model_id}
                </span>
                <SingleOverlay
                  image={image}
                  filterModelId={out.model_id}
                  showBoxes={showBoxes}
                  showHeatmap={showHeatmap}
                  showMask={showMask}
                  showXai={showXai}
                  activeDetId={activeDetId}
                />
              </div>
            ))}
          </div>
        ) : (
          <SingleOverlay
            image={image}
            showBoxes={showBoxes}
            showHeatmap={showHeatmap}
            showMask={showMask}
            showXai={showXai}
            activeDetId={activeDetId}
          />
        )}
      </div>
    </div>
  )
}
