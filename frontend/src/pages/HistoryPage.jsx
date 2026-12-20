import { useEffect, useState } from 'react'
import { deleteInspection, listInspections } from '../api/client'

export default function HistoryPage({ onNavigate, canDelete = true }) {
  const [runs, setRuns] = useState([])
  const [statusFilter, setStatusFilter] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  function loadRuns(status = statusFilter) {
    setLoading(true)
    setError('')
    listInspections({ status: status || undefined, limit: 100 })
      .then(setRuns)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    loadRuns(statusFilter)
  }, [statusFilter])

  async function handleDelete(event, runId) {
    event.stopPropagation()
    try {
      await deleteInspection(runId)
      setRuns((prev) => prev.filter((r) => r.id !== runId))
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">All inspection runs</h2>
        <div className="row">
          <select
            className="select"
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
          >
            <option value="">All statuses</option>
            <option value="completed">Completed</option>
            <option value="partial_failed">Partial failed</option>
            <option value="failed">Failed</option>
            <option value="canceled">Canceled</option>
          </select>
          <button type="button" className="btn btn-sm" onClick={() => loadRuns()}>
            Refresh
          </button>
        </div>
      </div>

      {error && <div className="panel-body"><div className="alert alert-error">{error}</div></div>}

      {loading ? (
        <div className="panel-body muted">Loading history...</div>
      ) : runs.length === 0 ? (
        <div className="empty-state">
          <h3>No matching inspection records</h3>
          <p>Run a new inspection to populate the log.</p>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate('#/inspect')}>
            New inspection
          </button>
        </div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Mode</th>
                <th>Status</th>
                <th>Images</th>
                <th>Defects</th>
                <th>Anomalies</th>
                <th>Review flags</th>
                <th>Avg quality</th>
                <th>Models</th>
                {canDelete && <th>Actions</th>}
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
                  <td className="small muted">{run.mode}</td>
                  <td>
                    <span className={`pill pill-${run.status}`}>{run.status.replace('_', ' ')}</span>
                  </td>
                  <td className="mono">{run.processed_images}/{run.total_images}</td>
                  <td className="mono">{run.defect_images}</td>
                  <td className="mono">{run.anomalous_images}</td>
                  <td className="mono">{run.review_flagged_images}</td>
                  <td className="mono">
                    {run.avg_quality_score != null ? run.avg_quality_score.toFixed(1) : '—'}
                  </td>
                  <td className="small muted">{run.selected_models.join(', ')}</td>
                  {canDelete && (
                    <td>
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        onClick={(e) => handleDelete(e, run.id)}
                      >
                        Delete
                      </button>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
