import { useState } from 'react'
import { login } from '../api/client'

export default function LoginPage({ notice = '', onAuthenticated }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  async function handleSubmit(event) {
    event.preventDefault()
    setError('')
    const trimmed = username.trim()
    if (!trimmed || !password) {
      setError('Enter both your username and password.')
      return
    }
    setSubmitting(true)
    try {
      const data = await login(trimmed, password)
      onAuthenticated(data.access_token, data.user)
    } catch (err) {
      setError(err.message || 'Sign in failed.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="auth-shell">
      <div className="auth-card panel">
        <div className="auth-brand">
          <div className="brand-mark" aria-hidden="true">SI</div>
          <div>
            <div className="brand-name" style={{ fontSize: 17 }}>SurfInspect</div>
            <div className="brand-sub">Surface quality control</div>
          </div>
        </div>

        <h1 className="auth-title">Sign in</h1>
        <p className="small muted" style={{ margin: '0 0 18px' }}>
          Use your inspector or administrator account to access surface inspections and reports.
        </p>

        {notice && <div className="alert alert-info">{notice}</div>}
        {error && <div className="alert alert-error">{error}</div>}

        <form className="stack-md" onSubmit={handleSubmit}>
          <div className="field">
            <label className="field-label" htmlFor="login-username">Username</label>
            <input
              id="login-username"
              className="input"
              type="text"
              autoComplete="username"
              autoFocus
              value={username}
              disabled={submitting}
              onChange={(e) => setUsername(e.target.value)}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="login-password">Password</label>
            <div className="password-field">
              <input
                id="login-password"
                className="input"
                type={showPassword ? 'text' : 'password'}
                autoComplete="current-password"
                value={password}
                disabled={submitting}
                onChange={(e) => setPassword(e.target.value)}
              />
              <button
                type="button"
                className="password-toggle"
                onClick={() => setShowPassword((v) => !v)}
              >
                {showPassword ? 'Hide' : 'Show'}
              </button>
            </div>
          </div>

          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {submitting ? 'Signing in...' : 'Sign in'}
          </button>
        </form>

        <div className="auth-foot">
          Accounts are managed by your system administrator.
        </div>
      </div>
    </div>
  )
}
