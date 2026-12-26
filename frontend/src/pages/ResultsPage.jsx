import { useEffect, useMemo, useState } from 'react'
import { downloadReport, generateReport, getInspection, updateImageReview } from '../api/client'
import InspectionCanvas from '../components/InspectionCanvas'

export default function ResultsPage({ runId, onNavigate }) {
  const [run, setRun] = useState(null)
  const [selectedImageId, setSelectedImageId] = useState(null)
  const [filterMode, setFilterMode] = useState('all')
  const [activeDetId, setActiveDetId] = useState(null)
  const [reviewStatus, setReviewStatus] = useState('pending')
  const [reviewNote, setReviewNote] = useState('')
  const [savingReview, setSavingReview] = useState(false)
  const [exporting, setExporting] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    setLoading(true)
    setError('')
    getInspection(runId)
      .then((data) => {
        if (!active) return
        setRun(data)
        setSelectedImageId(data.images?.[0]?.id || null)
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [runId])

  const filteredImages = useMemo(() => {
    const imgs = run?.images || []
    if (filterMode === 'defects') {
      return imgs.filter((img) =>
        Object.values(img.model_results || {}).some((o) => (o.detections || []).length > 0),
      )
    }
    if (filterMode === 'anomalies') {
      return imgs.filter((img) =>
        Object.values(img.model_results || {}).some((o) => o.anomaly?.is_anomalous),
      )
    }
    if (filterMode === 'review') {
      return imgs.filter((img) => img.review?.needs_human_review)
    }
    if (filterMode === 'errors') {
      return imgs.filter((img) => img.status === 'error')
    }
    return imgs
  }, [run, filterMode])

  const selectedImage = useMemo(() => {
    if (!run?.images) return null
    return run.images.find((i) => i.id === selectedImageId) || filteredImages[0] || null
  }, [run, selectedImageId, filteredImages])

  useEffect(() => {
    if (!selectedImage) return
    setReviewStatus(selectedImage.review?.review_status || 'pending')
    setReviewNote(selectedImage.review?.review_note || '')
    setActiveDetId(null)
  }, [selectedImage?.id])

  async function handleSaveReview() {
    if (!selectedImage) return
    setSavingReview(true)
    setMessage('')
    setError('')
    try {
      const updated = await updateImageReview(run.id, selectedImage.id, {
        reviewStatus,
        reviewNote,
      })
      setRun((prev) => ({
        ...prev,
        images: prev.images.map((i) => (i.id === updated.id ? updated : i)),
      }))
      setMessage('Review status saved.')
    } catch (err) {
      setError(err.message)
    } finally {
      setSavingReview(false)
    }
  }

  async function handleExport(format) {
    if (!run) return
    setExporting(format)
    setError('')
    setMessage('')
    try {
      const rep = await generateReport(run.id, format)
      await downloadReport(rep.download_url, rep.filename)
      setMessage(`Generated ${format.toUpperCase()} report: ${rep.filename}`)
    } catch (err) {
      setError(err.message)
    } finally {
      setExporting('')
    }
  }

  if (loading) {
    return <div className="panel panel-body muted">Loading inspection results...</div>
  }

  if (!run) {
    return (
      <div className="panel panel-body">
        <div className="alert alert-error">{error || 'Inspection run not found.'}</div>
        <button type="button" className="btn" onClick={() => onNavigate('#/history')}>
          Back to history
        </button>
      </div>
    )
  }

  const allOutputs = Object.values(selectedImage?.model_results || {})

  return (
    <div className="stack-md">
      <div className="row-between" style={{ flexWrap: 'wrap' }}>
        <div className="row-wrap">
          <button type="button" className="btn btn-sm" onClick={() => onNavigate('#/history')}>
            Back
          </button>
          <div>
            <strong style={{ fontSize: 15 }}>{run.label}</strong>
            <div className="mono small muted">Run {run.id.slice(0, 12)}</div>
          </div>
          <span className={`pill pill-${run.status}`}>{run.status.replace('_', ' ')}</span>
        </div>

        <div className="row-wrap">
          {['pdf', 'csv', 'json'].map((fmt) => (
            <button
              key={fmt}
              type="button"
              className={`btn btn-sm ${fmt === 'pdf' ? 'btn-primary' : ''}`}
              disabled={Boolean(exporting)}
              onClick={() => handleExport(fmt)}
            >
              {exporting === fmt ? `Exporting ${fmt.toUpperCase()}...` : `Export ${fmt.toUpperCase()}`}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}
      {message && <div className="alert alert-info">{message}</div>}

      <div className="row-wrap">
        {[
          { key: 'all', label: `All (${run.images.length})` },
          { key: 'defects', label: `Defects (${run.defect_images})` },
          { key: 'anomalies', label: `Anomalies (${run.anomalous_images})` },
          { key: 'review', label: `Review required (${run.review_flagged_images})` },
          { key: 'errors', label: `Errors (${run.failed_images})` },
        ].map((tab) => (
          <button
            key={tab.key}
            type="button"
            className={`btn btn-sm ${filterMode === tab.key ? 'btn-primary' : ''}`}
            onClick={() => setFilterMode(tab.key)}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div className="results-layout">
        <div className="filmstrip" aria-label="Inspected images">
          {filteredImages.length === 0 ? (
            <div className="panel panel-body small muted">No images match this filter.</div>
          ) : (
            filteredImages.map((img) => (
              <button
                key={img.id}
                type="button"
                className={`filmstrip-item ${selectedImage?.id === img.id ? 'active' : ''}`}
                onClick={() => setSelectedImageId(img.id)}
              >
                <img className="filmstrip-thumb" src={img.original_image_url} alt={img.filename} />
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div
                    className="small"
                    style={{ fontWeight: 500, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}
                  >
                    {img.filename}
                  </div>
                  <div className="row" style={{ marginTop: 3 }}>
                    <span className={`pill pill-${img.severity.level}`} style={{ fontSize: 11, padding: '1px 6px' }}>
                      {img.severity.level}
                    </span>
                    {img.review.needs_human_review && (
                      <span className="small" style={{ color: 'var(--moderate)' }}>Review</span>
                    )}
                  </div>
                </div>
              </button>
            ))
          )}
        </div>

        <div>
          <InspectionCanvas image={selectedImage} activeDetId={activeDetId} />
          <div className="disclaimer-bar">{run.disclaimer}</div>
        </div>

        {selectedImage && (
          <aside className="stack-md">
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Surface assessment</h2>
                <span className={`pill pill-${selectedImage.severity.level}`}>
                  {selectedImage.severity.level}
                </span>
              </div>
              <div className="panel-body stack-sm">
                <div className="row-between">
                  <span className="small muted">Quality score</span>
                  <span className="mono" style={{ fontSize: 18, fontWeight: 600 }}>
                    {selectedImage.severity.quality_score != null
                      ? `${selectedImage.severity.quality_score.toFixed(1)} / 100`
                      : 'N/A'}
                  </span>
                </div>
                <div className="row-between">
                  <span className="small muted">Affected area</span>
                  <span className="mono small">
                    {selectedImage.severity.affected_area_pct != null
                      ? `${selectedImage.severity.affected_area_pct.toFixed(2)}%`
                      : 'Not computed'}
                  </span>
                </div>
                <div className="row-between">
                  <span className="small muted">Processing time</span>
                  <span className="mono small">{selectedImage.processing_time_ms.toFixed(1)} ms</span>
                </div>
                {selectedImage.review.needs_human_review && (
                  <div className="caveat-note">
                    Flagged for human review: {selectedImage.review.reasons.join(', ').replaceAll('_', ' ')}.
                  </div>
                )}
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Model outputs</h2>
              </div>
              <div className="panel-body stack-md">
                {allOutputs.map((out) => (
                  <div key={out.model_id} className="stack-sm">
                    <div className="row-between">
                      <span style={{ fontWeight: 600, fontSize: 13 }}>{out.model_id}</span>
                      <span className="mono small muted">{out.latency_ms.toFixed(1)} ms</span>
                    </div>

                    {out.status === 'error' && (
                      <div className="alert alert-error" style={{ marginBottom: 0 }}>
                        {out.error}
                      </div>
                    )}

                    {out.anomaly && (
                      <div
                        style={{
                          padding: '8px 10px',
                          borderRadius: 'var(--radius-md)',
                          border: '1px solid var(--border)',
                          background: out.anomaly.is_anomalous ? 'var(--anomaly-soft)' : 'var(--surface-subtle)',
                        }}
                      >
                        <div className="row-between">
                          <span className="small">Anomaly score</span>
                          <span className="mono small" style={{ fontWeight: 600 }}>
                            {out.anomaly.score != null ? out.anomaly.score.toFixed(4) : 'N/A'}
                          </span>
                        </div>
                        <div className="row-between small muted" style={{ marginTop: 2 }}>
                          <span>Threshold: {out.anomaly.threshold != null ? out.anomaly.threshold.toFixed(4) : 'N/A'}</span>
                          <span>
                            {out.anomaly.is_anomalous === true
                              ? 'Anomalous'
                              : out.anomaly.is_anomalous === false
                                ? 'Normal'
                                : 'Scored'}
                          </span>
                        </div>
                      </div>
                    )}

                    {out.xai?.method && (
                      <div className="row-between small muted">
                        <span>
                          XAI ({out.xai.method}
                          {out.meta?.xai_target ? ` · ${out.meta.xai_target}` : ''})
                        </span>
                        <span className="mono">
                          {out.xai.status}
                          {typeof out.meta?.xai_explained_count === 'number'
                            ? ` (${out.meta.xai_explained_count})`
                            : ''}
                        </span>
                      </div>
                    )}

                    {out.family === 'supervised_detection' && out.status === 'success' && (
                      out.detections.length === 0 ? (
                        <div className="small muted">No known defects detected.</div>
                      ) : (
                        <div className="stack-sm">
                          {out.detections.map((det) => {
                            const key = `${out.model_id}-${det.id}`
                            return (
                              <div
                                key={key}
                                onMouseEnter={() => setActiveDetId(key)}
                                onMouseLeave={() => setActiveDetId(null)}
                                style={{
                                  border: '1px solid var(--border)',
                                  borderRadius: 'var(--radius-sm)',
                                  padding: '7px 9px',
                                  background: activeDetId === key ? 'var(--accent-soft)' : 'var(--surface)',
                                }}
                              >
                                <div className="row-between">
                                  <span style={{ fontWeight: 500, fontSize: 13 }}>{det.class_name}</span>
                                  <span className="mono small">{(det.confidence * 100).toFixed(1)}%</span>
                                </div>
                                <div className="row-between small muted" style={{ marginTop: 2 }}>
                                  <span className="mono">
                                    [{det.bbox.map((v) => Math.round(v)).join(', ')}]
                                  </span>
                                  {det.low_confidence && (
                                    <span style={{ color: 'var(--moderate)' }}>Low conf</span>
                                  )}
                                </div>
                              </div>
                            )
                          })}
                        </div>
                      )
                    )}
                  </div>
                ))}
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Inspector verification</h2>
                <span className={`pill pill-${selectedImage.review.review_status}`}>
                  {selectedImage.review.review_status}
                </span>
              </div>
              <div className="panel-body stack-sm">
                <select
                  className="select"
                  value={reviewStatus}
                  onChange={(e) => setReviewStatus(e.target.value)}
                >
                  <option value="pending">Pending review</option>
                  <option value="approved">Approved</option>
                  <option value="flagged">Flagged for re-check</option>
                  <option value="rejected">Rejected</option>
                </select>
                <textarea
                  className="textarea"
                  rows={2}
                  placeholder="Optional inspection note"
                  value={reviewNote}
                  onChange={(e) => setReviewNote(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={savingReview}
                  onClick={handleSaveReview}
                >
                  {savingReview ? 'Saving...' : 'Save decision'}
                </button>
              </div>
            </section>
          </aside>
        )}
      </div>
    </div>
  )
}
