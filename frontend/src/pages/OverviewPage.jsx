import { useEffect, useState } from 'react'
import { getAnalyticsSummary, listInspections } from '../api/client'

function formatDate(iso) {
  if (!iso) return '—'
  return new Date(iso).toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export default function OverviewPage({ models, onNavigate }) {
  const [summary, setSummary] = useState(null)
  const [runs, setRuns] = useState([])
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    Promise.all([getAnalyticsSummary(), listInspections({ limit: 8 })])
      .then(([sum, recentRuns]) => {
        if (!active) return
        setSummary(sum)
        setRuns(recentRuns)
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
  }, [])

  const readyModels = models.filter((m) => m.status === 'ready')

  return (
    <div className="stack-md">
      {error && <div className="alert alert-error">{error}</div>}

      <div className="metric-strip">
        <div className="metric-cell">
          <div className="metric-label">Images inspected</div>
          <div className="metric-value">{summary?.total_images ?? 0}</div>
        </div>
        <div className="metric-cell">
          <div className="metric-label">Defect images</div>
          <div className="metric-value" style={{ color: (summary?.defect_images || 0) > 0 ? 'var(--severe)' : undefined }}>
            {summary?.defect_images ?? 0}
          </div>
        </div>
        <div className="metric-cell">
          <div className="metric-label">Anomalies flagged</div>
          <div className="metric-value" style={{ color: (summary?.anomalous_images || 0) > 0 ? 'var(--anomaly)' : undefined }}>
            {summary?.anomalous_images ?? 0}
          </div>
        </div>
        <div className="metric-cell">
          <div className="metric-label">Pending review</div>
          <div className="metric-value" style={{ color: (summary?.review_flagged_images || 0) > 0 ? 'var(--moderate)' : undefined }}>
            {summary?.review_flagged_images ?? 0}
          </div>
        </div>
        <div className="metric-cell">
          <div className="metric-label">Average quality score</div>
          <div className="metric-value">
            {summary?.avg_quality_score != null ? `${summary.avg_quality_score.toFixed(1)}` : '—'}
          </div>
        </div>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Recent inspection runs</h2>
          <button type="button" className="btn btn-primary btn-sm" onClick={() => onNavigate('#/inspect')}>
            Start inspection
          </button>
        </div>

        {loading ? (
          <div className="panel-body muted">Loading inspection history...</div>
        ) : runs.length === 0 ? (
          <div className="empty-state">
            <h3>No inspections recorded yet</h3>
            <p>Upload a single steel micrograph or a shift batch to test the supervised and anomaly pipelines.</p>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('#/inspect')}>
              Upload images
            </button>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Status</th>
                  <th>Images</th>
                  <th>Defects</th>
                  <th>Anomalies</th>
                  <th>Quality</th>
                  <th>Models</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr
                    key={run.id}
                    className="clickable"
                    onClick={() => onNavigate(`#/inspections/${run.id}`)}
                  >
                    <td>
                      <div style={{ fontWeight: 500 }}>{run.label}</div>
                      <div className="mono small muted">{run.id.slice(0, 8)}</div>
                    </td>
                    <td>
                      <span className={`pill pill-${run.status}`}>{run.status.replace('_', ' ')}</span>
                    </td>
                    <td className="mono">{run.processed_images}/{run.total_images}</td>
                    <td className="mono">{run.defect_images}</td>
                    <td className="mono">{run.anomalous_images}</td>
                    <td className="mono">
                      {run.avg_quality_score != null ? `${run.avg_quality_score.toFixed(1)}` : '—'}
                    </td>
                    <td className="small muted">{run.selected_models.length} model(s)</td>
                    <td className="small muted">{formatDate(run.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Registered models</h2>
          <button type="button" className="btn btn-sm" onClick={() => onNavigate('#/models')}>
            Manage models
          </button>
        </div>
        <div className="panel-body">
          {readyModels.length === 0 && (
            <div className="alert alert-error">
              No models are currently ready. Open Models to inspect availability diagnostics.
            </div>
          )}
          <div className="row-wrap">
            {models.map((m) => (
              <div
                key={m.model_id}
                style={{
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius-md)',
                  padding: '10px 12px',
                  minWidth: '220px',
                }}
              >
                <div className="row-between">
                  <span style={{ fontWeight: 500 }}>{m.display_name}</span>
                  <span className={`pill pill-${m.status}`}>{m.status}</span>
                </div>
                <div className="small muted" style={{ marginTop: 3 }}>
                  {m.dataset || m.family}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  )
}
