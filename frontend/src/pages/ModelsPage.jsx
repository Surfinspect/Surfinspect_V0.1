import { useState } from 'react'
import { reloadModel } from '../api/client'

export default function ModelsPage({ models, onRefresh, canReload = true }) {
  const [reloadingId, setReloadingId] = useState('')
  const [error, setError] = useState('')

  async function handleReload(modelId) {
    setReloadingId(modelId)
    setError('')
    try {
      await reloadModel(modelId)
      await onRefresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setReloadingId('')
    }
  }

  return (
    <div className="stack-md">
      {error && <div className="alert alert-error">{error}</div>}

      <div className="alert alert-info">
        Add new models (Model A2, U-Net segmentation, Model B2) in <span className="mono">backend/models_registry.yaml</span> and reload here — no API route or UI code changes needed.
      </div>

      <div className="models-grid">
        {models.map((m) => {
          const caps = Object.entries(m.capabilities || {})
            .filter(([, enabled]) => Boolean(enabled))
            .map(([name]) => name.replaceAll('_', ' '))

          return (
            <section key={m.model_id} className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">{m.display_name}</h2>
                  <div className="mono small muted">{m.model_id}</div>
                </div>
                <span className={`pill pill-${m.status}`}>{m.status}</span>
              </div>

              <div className="panel-body stack-sm">
                <p className="small muted" style={{ margin: 0 }}>{m.description}</p>

                <div className="row-between small">
                  <span className="muted">Version</span>
                  <span className="mono">{m.version}</span>
                </div>
                <div className="row-between small">
                  <span className="muted">Dataset</span>
                  <span>{m.dataset || '—'}</span>
                </div>
                <div className="row-between small">
                  <span className="muted">Device</span>
                  <span className="mono">{m.device}</span>
                </div>
                <div className="row-between small">
                  <span className="muted">Trained from scratch</span>
                  <span>
                    {m.trained_from_scratch === true
                      ? 'Yes'
                      : m.trained_from_scratch === false
                        ? 'No (pretrained)'
                        : 'Unverified'}
                  </span>
                </div>

                {caps.length > 0 && (
                  <div className="row-wrap" style={{ marginTop: 4 }}>
                    {caps.map((cap) => (
                      <span key={cap} className="pill pill-neutral">{cap}</span>
                    ))}
                  </div>
                )}

                {m.status === 'unavailable' && m.unavailable_reason && (
                  <div className="alert alert-error" style={{ marginBottom: 0, marginTop: 6 }}>
                    {m.unavailable_reason}
                  </div>
                )}

                {m.caveat && <div className="caveat-note">{m.caveat}</div>}

                {canReload && (
                  <div style={{ marginTop: 6 }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={reloadingId === m.model_id}
                      onClick={() => handleReload(m.model_id)}
                    >
                      {reloadingId === m.model_id ? 'Reloading...' : 'Reload adapter'}
                    </button>
                  </div>
                )}
              </div>
            </section>
          )
        })}
      </div>
    </div>
  )
}
