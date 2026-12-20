import { useEffect, useState } from 'react'
import { downloadReport, listReports } from '../api/client'

function formatBytes(bytes) {
  if (!bytes) return '0 B'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export default function ReportsPage({ onNavigate }) {
  const [reports, setReports] = useState([])
  const [loading, setLoading] = useState(true)
  const [downloadingId, setDownloadingId] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    listReports({ limit: 100 })
      .then(setReports)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false))
  }, [])

  async function handleDownload(rep) {
    setDownloadingId(rep.id)
    setError('')
    try {
      await downloadReport(rep.download_url, rep.filename)
    } catch (err) {
      setError(err.message)
    } finally {
      setDownloadingId('')
    }
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">Generated inspection reports</h2>
        <button type="button" className="btn btn-sm" onClick={() => onNavigate('#/history')}>
          Browse runs to export
        </button>
      </div>

      {error && <div className="panel-body"><div className="alert alert-error">{error}</div></div>}

      {loading ? (
        <div className="panel-body muted">Loading reports...</div>
      ) : reports.length === 0 ? (
        <div className="empty-state">
          <h3>No reports generated yet</h3>
          <p>Open any completed inspection run to export a PDF, CSV, or JSON report.</p>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate('#/history')}>
            Open inspection history
          </button>
        </div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>File</th>
                <th>Format</th>
                <th>Run</th>
                <th>Size</th>
                <th>Created</th>
                <th>Download</th>
              </tr>
            </thead>
            <tbody>
              {reports.map((rep) => (
                <tr key={rep.id}>
                  <td style={{ fontWeight: 500 }}>{rep.filename}</td>
                  <td><span className="pill pill-neutral">{rep.format}</span></td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => onNavigate(`#/inspections/${rep.run_id}`)}
                    >
                      <span className="mono">{rep.run_id.slice(0, 8)}</span>
                    </button>
                  </td>
                  <td className="mono small">{formatBytes(rep.size_bytes)}</td>
                  <td className="small muted">{new Date(rep.created_at).toLocaleString()}</td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={downloadingId === rep.id}
                      onClick={() => handleDownload(rep)}
                    >
                      {downloadingId === rep.id ? 'Downloading...' : 'Download'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
