import { useEffect, useState } from 'react'
import { createUser, listUsers, updateUser } from '../api/client'

export default function UsersPage({ currentUser }) {
  const [users, setUsers] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  const [username, setUsername] = useState('')
  const [fullName, setFullName] = useState('')
  const [password, setPassword] = useState('')
  const [role, setRole] = useState('operator')
  const [creating, setCreating] = useState(false)

  const [resetTarget, setResetTarget] = useState(null)
  const [resetPassword, setResetPassword] = useState('')
  const [savingUserId, setSavingUserId] = useState('')

  function loadUsers() {
    setLoading(true)
    setError('')
    listUsers()
      .then(setUsers)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    loadUsers()
  }, [])

  async function handleCreate(event) {
    event.preventDefault()
    setError('')
    setMessage('')
    if (username.trim().length < 3) {
      setError('Username must be at least 3 characters.')
      return
    }
    if (password.length < 6) {
      setError('Password must be at least 6 characters.')
      return
    }

    setCreating(true)
    try {
      const created = await createUser({
        username: username.trim(),
        fullName: fullName.trim(),
        password,
        role,
      })
      setUsers((prev) => [created, ...prev])
      setUsername('')
      setFullName('')
      setPassword('')
      setRole('operator')
      setMessage(`Created account '${created.username}'.`)
    } catch (err) {
      setError(err.message)
    } finally {
      setCreating(false)
    }
  }

  async function handlePatch(userId, payload, successMsg) {
    setSavingUserId(userId)
    setError('')
    setMessage('')
    try {
      const updated = await updateUser(userId, payload)
      setUsers((prev) => prev.map((u) => (u.id === updated.id ? updated : u)))
      setMessage(successMsg)
      return true
    } catch (err) {
      setError(err.message)
      return false
    } finally {
      setSavingUserId('')
    }
  }

  async function handleResetSubmit(event) {
    event.preventDefault()
    if (!resetTarget) return
    if (resetPassword.length < 6) {
      setError('New password must be at least 6 characters.')
      return
    }
    const ok = await handlePatch(
      resetTarget.id,
      { password: resetPassword },
      `Password reset for '${resetTarget.username}'.`,
    )
    if (ok) {
      setResetTarget(null)
      setResetPassword('')
    }
  }

  return (
    <div className="inspect-grid">
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Operator and admin accounts</h2>
          <button type="button" className="btn btn-sm" onClick={loadUsers}>
            Refresh
          </button>
        </div>

        <div className="panel-body" style={{ paddingBottom: 0 }}>
          {error && <div className="alert alert-error">{error}</div>}
          {message && <div className="alert alert-info">{message}</div>}
        </div>

        {loading ? (
          <div className="panel-body muted">Loading accounts...</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Account</th>
                  <th>Role</th>
                  <th>Status</th>
                  <th>Created</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => {
                  const isSelf = currentUser?.id === u.id
                  const busy = savingUserId === u.id
                  return (
                    <tr key={u.id}>
                      <td>
                        <div style={{ fontWeight: 500 }}>
                          {u.username}{' '}
                          {isSelf && <span className="small muted">(you)</span>}
                        </div>
                        <div className="small muted">{u.full_name || '—'}</div>
                      </td>
                      <td>
                        <select
                          className="select"
                          aria-label={`Role for ${u.username}`}
                          value={u.role}
                          disabled={isSelf || busy}
                          onChange={(e) =>
                            handlePatch(
                              u.id,
                              { role: e.target.value },
                              `Updated role for '${u.username}'.`,
                            )
                          }
                        >
                          <option value="operator">Operator</option>
                          <option value="admin">Admin</option>
                        </select>
                      </td>
                      <td>
                        <span className={`pill ${u.is_active ? 'pill-ready' : 'pill-error'}`}>
                          {u.is_active ? 'active' : 'inactive'}
                        </span>
                      </td>
                      <td className="small muted">
                        {new Date(u.created_at).toLocaleDateString()}
                      </td>
                      <td>
                        <div className="row">
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={busy}
                            onClick={() => {
                              setResetTarget(u)
                              setResetPassword('')
                            }}
                          >
                            Reset password
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${u.is_active ? 'btn-danger' : ''}`}
                            disabled={isSelf || busy}
                            onClick={() =>
                              handlePatch(
                                u.id,
                                { is_active: !u.is_active },
                                u.is_active
                                  ? `Deactivated '${u.username}'.`
                                  : `Reactivated '${u.username}'.`,
                              )
                            }
                          >
                            {u.is_active ? 'Deactivate' : 'Reactivate'}
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <aside className="stack-md">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Create account</h2>
          </div>
          <div className="panel-body">
            <form className="stack-md" onSubmit={handleCreate}>
              <div className="field">
                <label className="field-label" htmlFor="new-username">Username</label>
                <input
                  id="new-username"
                  className="input"
                  type="text"
                  placeholder="e.g. operator_line1"
                  value={username}
                  disabled={creating}
                  onChange={(e) => setUsername(e.target.value)}
                />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="new-fullname">Full name</label>
                <input
                  id="new-fullname"
                  className="input"
                  type="text"
                  placeholder="Optional display name"
                  value={fullName}
                  disabled={creating}
                  onChange={(e) => setFullName(e.target.value)}
                />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="new-password">Temporary password</label>
                <input
                  id="new-password"
                  className="input"
                  type="password"
                  placeholder="At least 6 characters"
                  value={password}
                  disabled={creating}
                  onChange={(e) => setPassword(e.target.value)}
                />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="new-role">Role</label>
                <select
                  id="new-role"
                  className="select"
                  value={role}
                  disabled={creating}
                  onChange={(e) => setRole(e.target.value)}
                >
                  <option value="operator">Operator (inspect, review, export)</option>
                  <option value="admin">Admin (full access + account management)</option>
                </select>
              </div>

              <button type="submit" className="btn btn-primary" disabled={creating}>
                {creating ? 'Creating...' : 'Create account'}
              </button>
            </form>
          </div>
        </section>

        {resetTarget && (
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Reset password for {resetTarget.username}</h2>
              <button type="button" className="btn btn-sm" onClick={() => setResetTarget(null)}>
                Cancel
              </button>
            </div>
            <div className="panel-body">
              <form className="stack-md" onSubmit={handleResetSubmit}>
                <div className="field">
                  <label className="field-label" htmlFor="reset-pw">New password</label>
                  <input
                    id="reset-pw"
                    className="input"
                    type="password"
                    placeholder="At least 6 characters"
                    value={resetPassword}
                    onChange={(e) => setResetPassword(e.target.value)}
                  />
                </div>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={savingUserId === resetTarget.id}
                >
                  Save new password
                </button>
              </form>
            </div>
          </section>
        )}
      </aside>
    </div>
  )
}
