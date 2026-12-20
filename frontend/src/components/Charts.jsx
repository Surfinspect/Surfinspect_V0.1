export function HorizontalBarChart({ data, labelKey, valueKey, color = '#1a5f7a' }) {
  if (!data || data.length === 0) {
    return <div className="empty-state">No data yet. Run an inspection to populate this chart.</div>
  }
  const maxVal = Math.max(1, ...data.map((d) => Number(d[valueKey]) || 0))

  return (
    <div className="stack-sm" role="img" aria-label="Distribution bar chart">
      {data.map((item) => {
        const val = Number(item[valueKey]) || 0
        const pct = Math.max(0, Math.min(100, (val / maxVal) * 100))
        return (
          <div key={String(item[labelKey])} style={{ display: 'grid', gridTemplateColumns: '128px minmax(0, 1fr) 44px', gap: '10px', alignItems: 'center' }}>
            <span className="small" style={{ color: 'var(--ink)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {item[labelKey]}
            </span>
            <div style={{ height: '14px', background: 'var(--canvas)', borderRadius: '3px', overflow: 'hidden' }}>
              <div style={{ width: `${pct}%`, height: '100%', background: typeof color === 'function' ? color(item[labelKey]) : color, borderRadius: '3px' }} />
            </div>
            <span className="mono small" style={{ textAlign: 'right', color: 'var(--ink-secondary)' }}>
              {val}
            </span>
          </div>
        )
      })}
    </div>
  )
}

export function TrendLineChart({ data }) {
  if (!data || data.length === 0) {
    return <div className="empty-state">No inspection trend data recorded yet.</div>
  }
  const width = 560
  const height = 190
  const pad = { top: 14, right: 18, bottom: 28, left: 32 }
  const innerW = width - pad.left - pad.right
  const innerH = height - pad.top - pad.bottom
  const maxY = Math.max(1, ...data.map((d) => Math.max(d.inspected || 0, d.defects || 0)))

  const xFor = (idx) =>
    data.length === 1 ? pad.left + innerW / 2 : pad.left + (idx / (data.length - 1)) * innerW
  const yFor = (val) => pad.top + innerH - (val / maxY) * innerH

  const pathFor = (key) =>
    data.map((d, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(d[key] || 0).toFixed(1)}`).join(' ')

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.5, 1].map((t) => {
          const y = pad.top + innerH * (1 - t)
          return (
            <g key={t}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} stroke="#d9e2ec" strokeWidth="1" />
              <text x={pad.left - 6} y={y + 4} fontSize="10" fill="#7b8794" textAnchor="end" fontFamily="IBM Plex Mono, monospace">
                {Math.round(maxY * t)}
              </text>
            </g>
          )
        })}

        <path d={pathFor('inspected')} fill="none" stroke="#1a5f7a" strokeWidth="2.2" />
        <path d={pathFor('defects')} fill="none" stroke="#b42318" strokeWidth="2" />
        <path d={pathFor('anomalies')} fill="none" stroke="#6941c6" strokeWidth="1.8" strokeDasharray="4 3" />

        {data.map((d, i) => (
          <g key={d.date}>
            <circle cx={xFor(i)} cy={yFor(d.inspected || 0)} r="3" fill="#1a5f7a" />
            {(i === 0 || i === data.length - 1 || data.length <= 6) && (
              <text x={xFor(i)} y={height - 8} fontSize="10" fill="#7b8794" textAnchor="middle" fontFamily="IBM Plex Mono, monospace">
                {d.date.slice(5)}
              </text>
            )}
          </g>
        ))}
      </svg>

      <div className="row-wrap small muted" style={{ marginTop: 6 }}>
        <span><strong style={{ color: '#1a5f7a' }}>—</strong> Inspected</span>
        <span><strong style={{ color: '#b42318' }}>—</strong> Defects</span>
        <span><strong style={{ color: '#6941c6' }}>- -</strong> Anomalies</span>
      </div>
    </div>
  )
}
