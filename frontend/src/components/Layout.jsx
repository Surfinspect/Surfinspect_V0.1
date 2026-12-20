const BASE_NAV_ITEMS = [
  { key: 'overview', label: 'Overview', href: '#/' },
  { key: 'inspect', label: 'New inspection', href: '#/inspect' },
  { key: 'history', label: 'Inspection history', href: '#/history' },
  { key: 'analytics', label: 'Analytics', href: '#/analytics' },
  { key: 'reports', label: 'Reports', href: '#/reports' },
  { key: 'models', label: 'Models', href: '#/models' },
]

export default function Layout({
  activeRoute,
  title,
  health,
  authEnabled,
  user,
  onNavigate,
  onOpenChangePassword,
  onLogout,
  headerActions,
  children,
}) {
  const apiReady = health?.status === 'ok'
  const showUsersNav = authEnabled && user?.role === 'admin'
  const navItems = showUsersNav
    ? [...BASE_NAV_ITEMS, { key: 'users', label: 'Users', href: '#/users' }]
    : BASE_NAV_ITEMS

  return (
    <div className="shell">
      <aside className="sidebar" aria-label="Primary navigation">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">SI</div>
          <div>
            <div className="brand-name">SurfInspect</div>
            <div className="brand-sub">Surface quality control</div>
          </div>
        </div>

        <nav className="nav-list">
          {navItems.map((item) => (
            <button
              key={item.key}
              type="button"
              className={`nav-link ${activeRoute === item.key ? 'active' : ''}`}
              onClick={() => onNavigate(item.href)}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-footer stack-sm">
          {authEnabled && user && (
            <div className="sidebar-user">
              <div className="row-between">
                <strong style={{ fontSize: 13 }}>{user.username}</strong>
                <span className="pill pill-neutral" style={{ fontSize: 11, padding: '1px 6px' }}>
                  {user.role}
                </span>
              </div>
              <div className="row" style={{ marginTop: 8, gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ flex: 1, fontSize: 12 }}
                  onClick={onOpenChangePassword}
                >
                  Password
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ flex: 1, fontSize: 12 }}
                  onClick={onLogout}
                >
                  Sign out
                </button>
              </div>
            </div>
          )}

          {apiReady ? (
            <div>
              Backend connected
              <div className="small muted mono">
                {health.models_ready}/{health.models_total} models ready
              </div>
            </div>
          ) : (
            <div style={{ color: 'var(--severe)' }}>Backend unreachable</div>
          )}
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <h1 className="topbar-title">{title}</h1>
          <div className="topbar-right">
            {headerActions}
            <span className={`pill ${apiReady ? 'pill-ready' : 'pill-error'}`}>
              <span className="pill-dot" />
              {apiReady ? 'API ready' : 'API offline'}
            </span>
          </div>
        </header>

        <main className="content">{children}</main>
      </div>
    </div>
  )
}
