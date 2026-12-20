import { useEffect, useState } from 'react'
import { getAnalyticsModels, getAnalyticsSummary } from '../api/client'
import { HorizontalBarChart, TrendLineChart } from '../components/Charts'

const SEVERITY_COLORS = {
  none: '#067647',
  minor: '#1a5f7a',
  moderate: '#b54708',
  severe: '#b42318',
  unknown: '#7b8794',
}

export default function AnalyticsPage() {
  const [summary, setSummary] = useState(null)
  const [models, setModels] = useState([])
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([getAnalyticsSummary(), getAnalyticsModels()])
      .then(([sum, comp]) => {
        setSummary(sum)
        setModels(comp)
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return <div className="panel panel-body muted">Loading analytics...</div>
  }

  return (
    <div className="stack-md">
      {error && <div className="alert alert-error">{error}</div>}

      <div className="charts-grid">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Defect category distribution</h2>
            <span className="mono small muted">{summary?.total_detections ?? 0} total</span>
          </div>
          <div className="panel-body">
            <HorizontalBarChart
              data={summary?.class_distribution || []}
              labelKey="class_name"
              valueKey="count"
              color="#1a5f7a"
            />
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Severity distribution</h2>
            <span className="mono small muted">{summary?.total_images ?? 0} images</span>
          </div>
          <div className="panel-body">
            <HorizontalBarChart
              data={summary?.severity_distribution || []}
              labelKey="level"
              valueKey="count"
              color={(lvl) => SEVERITY_COLORS[lvl] || '#7b8794'}
            />
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Inspection activity trend</h2>
        </div>
        <div className="panel-body">
          <TrendLineChart data={summary?.daily_trend || []} />
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Model execution comparison</h2>
        </div>
        {models.length === 0 ? (
          <div className="empty-state">No model executions logged yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model ID</th>
                  <th>Version</th>
                  <th>Family</th>
                  <th>Runs</th>
                  <th>Errors</th>
                  <th>Avg latency</th>
                  <th>Total detections</th>
                  <th>Avg detections / image</th>
                  <th>Anomalous flags</th>
                </tr>
              </thead>
              <tbody>
                {models.map((row) => (
                  <tr key={row.model_id}>
                    <td className="mono" style={{ fontWeight: 500 }}>{row.model_id}</td>
                    <td className="mono small">{row.model_version}</td>
                    <td className="small muted">{row.family.replace('_', ' ')}</td>
                    <td className="mono">{row.runs}</td>
                    <td className="mono">{row.error_count}</td>
                    <td className="mono">{row.avg_latency_ms.toFixed(1)} ms</td>
                    <td className="mono">{row.total_detections}</td>
                    <td className="mono">{row.avg_detections_per_image.toFixed(2)}</td>
                    <td className="mono">{row.anomalous_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}
