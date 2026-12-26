import { useEffect, useMemo, useRef, useState } from 'react'
import {
  cancelBatchInspection,
  runSingleInspection,
  startBatchInspection,
  subscribeBatchStream,
} from '../api/client'

const ALLOWED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'])

function isSupportedImage(file) {
  const idx = file.name.lastIndexOf('.')
  if (idx < 0) return false
  return ALLOWED_EXTENSIONS.has(file.name.slice(idx).toLowerCase())
}

export default function InspectPage({ models, onNavigate }) {
  const [files, setFiles] = useState([])
  const [label, setLabel] = useState('')
  const [selectedModelIds, setSelectedModelIds] = useState([])
  const [params, setParams] = useState({ review_conf_thresh: 0.5 })
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [isRunning, setIsRunning] = useState(false)
  const [batchState, setBatchState] = useState(null)

  const fileInputRef = useRef(null)
  const folderInputRef = useRef(null)
  const streamAbortRef = useRef(null)
  const filesRef = useRef([])

  useEffect(() => {
    filesRef.current = files
  }, [files])

  useEffect(() => {
    if (folderInputRef.current) {
      folderInputRef.current.webkitdirectory = true
      folderInputRef.current.directory = true
    }
    return () => {
      for (const item of filesRef.current) URL.revokeObjectURL(item.previewUrl)
      streamAbortRef.current?.abort()
    }
  }, [])

  // Default to ready demo models on initial load so users can run immediately.
  useEffect(() => {
    if (selectedModelIds.length > 0 || models.length === 0) return
    const ready = models.filter((m) => m.status === 'ready')
    if (ready.length > 0) {
      const defaults = ready.slice(0, 2).map((m) => m.model_id)
      setSelectedModelIds(defaults)
      const nextParams = { review_conf_thresh: 0.5 }
      for (const m of ready) {
        for (const [k, field] of Object.entries(m.params_schema || {})) {
          nextParams[k] = field.default
        }
      }
      setParams(nextParams)
    }
  }, [models, selectedModelIds.length])

  const activeParamFields = useMemo(() => {
    const collected = {}
    for (const m of models) {
      if (!selectedModelIds.includes(m.model_id)) continue
      for (const [key, spec] of Object.entries(m.params_schema || {})) {
        if (!collected[key]) collected[key] = spec
      }
    }
    return collected
  }, [models, selectedModelIds])

  function addFiles(rawList) {
    setError('')
    const incoming = Array.from(rawList || [])
    const valid = incoming.filter(isSupportedImage)
    const rejectedCount = incoming.length - valid.length

    if (valid.length === 0) {
      setError('No supported images selected. Choose JPG, PNG, BMP, or TIFF files.')
      return
    }
    if (rejectedCount > 0) {
      setError(`Skipped ${rejectedCount} unsupported file(s).`)
    }

    const mapped = valid.map((file, idx) => ({
      key: `${file.name}-${file.size}-${Date.now()}-${idx}`,
      file,
      previewUrl: URL.createObjectURL(file),
    }))
    setFiles((prev) => [...prev, ...mapped])
  }

  function removeFile(key) {
    setFiles((prev) => {
      const target = prev.find((f) => f.key === key)
      if (target) URL.revokeObjectURL(target.previewUrl)
      return prev.filter((f) => f.key !== key)
    })
  }

  function clearFiles() {
    for (const item of files) URL.revokeObjectURL(item.previewUrl)
    setFiles([])
  }

  function toggleModel(modelId) {
    setSelectedModelIds((prev) =>
      prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId],
    )
  }

  async function handleRun() {
    setError('')
    if (files.length === 0) {
      setError('Add at least one surface image before running an inspection.')
      return
    }
    if (selectedModelIds.length === 0) {
      setError('Select at least one ready model to run.')
      return
    }

    setIsRunning(true)
    setBatchState(null)

    try {
      if (files.length === 1) {
        const run = await runSingleInspection({
          file: files[0].file,
          modelIds: selectedModelIds,
          params,
          label: label.trim() || files[0].file.name,
        })
        onNavigate(`#/inspections/${run.id}`)
        return
      }

      const started = await startBatchInspection({
        files: files.map((f) => f.file),
        modelIds: selectedModelIds,
        params,
        label: label.trim() || `Batch (${files.length} images)`,
      })
      setBatchState({
        runId: started.id,
        current: 0,
        total: started.total_images,
        percent: 0,
        lastFile: 'Starting batch...',
      })

      const controller = new AbortController()
      streamAbortRef.current = controller
      subscribeBatchStream(started.id, {
        signal: controller.signal,
        onEvent: (evt) => {
          if (evt.event === 'init') {
            setBatchState((prev) => ({ ...prev, total: evt.total, lastFile: 'Running models...' }))
          } else if (evt.event === 'result') {
            setBatchState({
              runId: started.id,
              current: evt.current,
              total: evt.total,
              percent: evt.percent,
              lastFile: evt.image?.filename || '',
            })
          } else if (evt.event === 'done') {
            setIsRunning(false)
            onNavigate(`#/inspections/${started.id}`)
          }
        },
        onError: (err) => {
          setIsRunning(false)
          setError(`Lost live progress stream: ${err.message}. You can open the run in History.`)
        },
      })
    } catch (err) {
      setIsRunning(false)
      setError(err.message)
    }
  }

  async function handleCancel() {
    if (!batchState?.runId) return
    await cancelBatchInspection(batchState.runId).catch(() => {})
    streamAbortRef.current?.abort()
    setIsRunning(false)
    setError('Batch cancellation requested.')
  }

  return (
    <div className="inspect-grid">
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Surface images</h2>
          {files.length > 0 && (
            <button type="button" className="btn btn-sm" onClick={clearFiles} disabled={isRunning}>
              Clear queue ({files.length})
            </button>
          )}
        </div>

        <div className="panel-body">
          {error && <div className="alert alert-error">{error}</div>}

          <div
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragging(false)
              addFiles(e.dataTransfer.files)
            }}
          >
            <div style={{ fontWeight: 500, fontSize: '15px' }}>
              Drop steel surface images here
            </div>
            <div className="small muted" style={{ marginTop: 4 }}>
              Accepts JPG, PNG, BMP, and TIFF. Upload one image for immediate review or a batch for parallel processing.
            </div>
            <div className="dropzone-actions">
              <button
                type="button"
                className="btn btn-primary"
                disabled={isRunning}
                onClick={() => fileInputRef.current?.click()}
              >
                Choose images
              </button>
              <button
                type="button"
                className="btn"
                disabled={isRunning}
                onClick={() => folderInputRef.current?.click()}
              >
                Choose folder
              </button>
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff"
              multiple
              hidden
              onChange={(e) => {
                addFiles(e.target.files)
                e.target.value = ''
              }}
            />
            <input
              ref={folderInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff"
              multiple
              hidden
              onChange={(e) => {
                addFiles(e.target.files)
                e.target.value = ''
              }}
            />
          </div>

          {files.length > 0 && (
            <div className="queue-grid">
              {files.map((item) => (
                <div key={item.key} className="queue-item">
                  <img src={item.previewUrl} alt={item.file.name} />
                  <div className="queue-item-name" title={item.file.name}>
                    {item.file.name}
                  </div>
                  {!isRunning && (
                    <button
                      type="button"
                      className="queue-remove"
                      aria-label={`Remove ${item.file.name}`}
                      onClick={() => removeFile(item.key)}
                    >
                      ×
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          {batchState && (
            <div style={{ marginTop: 18 }}>
              <div className="row-between small" style={{ marginBottom: 6 }}>
                <span>Processing: {batchState.lastFile}</span>
                <span className="mono">
                  {batchState.current}/{batchState.total} ({batchState.percent.toFixed(0)}%)
                </span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${batchState.percent}%` }} />
              </div>
              <div className="row" style={{ marginTop: 10 }}>
                <button type="button" className="btn btn-danger btn-sm" onClick={handleCancel}>
                  Cancel batch
                </button>
              </div>
            </div>
          )}
        </div>
      </section>

      <aside className="stack-md">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Models to run</h2>
          </div>
          <div className="panel-body">
            {models.length === 0 ? (
              <div className="muted small">No models returned by the backend.</div>
            ) : (
              models.map((m) => {
                const isReady = m.status === 'ready'
                const isSelected = selectedModelIds.includes(m.model_id)
                return (
                  <div
                    key={m.model_id}
                    className={`model-option ${isSelected ? 'selected' : ''} ${!isReady ? 'disabled' : ''}`}
                  >
                    <div className="model-option-head">
                      <label className="model-option-check">
                        <input
                          type="checkbox"
                          checked={isSelected}
                          disabled={!isReady || isRunning}
                          onChange={() => toggleModel(m.model_id)}
                          style={{ marginTop: 3 }}
                        />
                        <div>
                          <div style={{ fontWeight: 500 }}>{m.display_name}</div>
                          <div className="small muted">{m.dataset || m.family}</div>
                        </div>
                      </label>
                      <span className={`pill pill-${m.status}`}>{m.status}</span>
                    </div>
                    {!isReady && m.unavailable_reason && (
                      <div className="small muted" style={{ marginTop: 6 }}>
                        {m.unavailable_reason}
                      </div>
                    )}
                    {isReady && m.caveat && <div className="caveat-note">{m.caveat}</div>}
                  </div>
                )
              })
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Run configuration</h2>
          </div>
          <div className="panel-body stack-md">
            <div className="field">
              <label className="field-label" htmlFor="run-label">Run label (optional)</label>
              <input
                id="run-label"
                className="input"
                type="text"
                placeholder="e.g. Line 2 shift check"
                value={label}
                disabled={isRunning}
                onChange={(e) => setLabel(e.target.value)}
              />
            </div>

            {Object.entries(activeParamFields).map(([key, spec]) => {
              const currentVal = params[key] ?? spec.default
              if (spec.type === 'bool') {
                return (
                  <div key={key} className="field">
                    <label
                      className="row"
                      htmlFor={`param-${key}`}
                      style={{ gap: 8, cursor: isRunning ? 'not-allowed' : 'pointer' }}
                    >
                      <input
                        id={`param-${key}`}
                        type="checkbox"
                        checked={Boolean(currentVal)}
                        disabled={isRunning}
                        onChange={(e) =>
                          setParams((prev) => ({ ...prev, [key]: e.target.checked }))
                        }
                      />
                      <span className="field-label" style={{ margin: 0 }}>{spec.label}</span>
                    </label>
                    {spec.description && <span className="field-hint">{spec.description}</span>}
                  </div>
                )
              }

              if (spec.type === 'select') {
                return (
                  <div key={key} className="field">
                    <label className="field-label" htmlFor={`param-${key}`}>{spec.label}</label>
                    <select
                      id={`param-${key}`}
                      className="select"
                      value={String(currentVal)}
                      disabled={isRunning}
                      onChange={(e) =>
                        setParams((prev) => ({ ...prev, [key]: e.target.value }))
                      }
                    >
                      {(spec.options || []).map((opt) => (
                        <option key={opt} value={opt}>{opt}</option>
                      ))}
                    </select>
                    {spec.description && <span className="field-hint">{spec.description}</span>}
                  </div>
                )
              }

              return (
                <div key={key} className="field">
                  <div className="row-between">
                    <label className="field-label" htmlFor={`param-${key}`}>{spec.label}</label>
                    <span className="mono small muted">
                      {Number(currentVal).toFixed(spec.type === 'int' ? 0 : 2)}
                    </span>
                  </div>
                  <input
                    id={`param-${key}`}
                    type="range"
                    min={spec.min ?? 0}
                    max={spec.max ?? 1}
                    step={spec.step ?? 0.05}
                    value={currentVal}
                    disabled={isRunning}
                    onChange={(e) =>
                      setParams((prev) => ({ ...prev, [key]: Number(e.target.value) }))
                    }
                  />
                  {spec.description && <span className="field-hint">{spec.description}</span>}
                </div>
              )
            })}

            <div className="field">
              <div className="row-between">
                <label className="field-label" htmlFor="review-thresh">
                  Human review confidence threshold
                </label>
                <span className="mono small muted">
                  {Number(params.review_conf_thresh ?? 0.5).toFixed(2)}
                </span>
              </div>
              <input
                id="review-thresh"
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={params.review_conf_thresh ?? 0.5}
                disabled={isRunning}
                onChange={(e) =>
                  setParams((prev) => ({ ...prev, review_conf_thresh: Number(e.target.value) }))
                }
              />
              <span className="field-hint">
                Detections below this confidence are flagged for manual verification.
              </span>
            </div>

            <button
              type="button"
              className="btn btn-primary"
              disabled={isRunning || files.length === 0 || selectedModelIds.length === 0}
              onClick={handleRun}
            >
              {isRunning
                ? 'Running inspection...'
                : files.length > 1
                  ? `Run batch inspection (${files.length})`
                  : 'Run inspection'}
            </button>
          </div>
        </section>
      </aside>
    </div>
  )
}
