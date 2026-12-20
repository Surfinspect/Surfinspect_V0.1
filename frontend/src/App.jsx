import { useCallback, useEffect, useState } from 'react'
import {
  getAuthToken,
  getCurrentUser,
  getHealth,
  listModels,
  setAuthToken,
  setUnauthorizedHandler,
} from './api/client'
import ChangePasswordModal from './components/ChangePasswordModal'
import Layout from './components/Layout'
import AnalyticsPage from './pages/AnalyticsPage'
import HistoryPage from './pages/HistoryPage'
import InspectPage from './pages/InspectPage'
import LoginPage from './pages/LoginPage'
import ModelsPage from './pages/ModelsPage'
import OverviewPage from './pages/OverviewPage'
import ReportsPage from './pages/ReportsPage'
import ResultsPage from './pages/ResultsPage'
import UsersPage from './pages/UsersPage'

function parseHash() {
  const raw = (window.location.hash || '#/').replace(/^#/, '')
  const runMatch = raw.match(/^\/inspections\/([^/?]+)/)
  if (runMatch) {
    return { route: 'results', runId: decodeURIComponent(runMatch[1]) }
  }
  if (raw.startsWith('/inspect')) return { route: 'inspect', runId: null }
  if (raw.startsWith('/history')) return { route: 'history', runId: null }
  if (raw.startsWith('/analytics')) return { route: 'analytics', runId: null }
  if (raw.startsWith('/reports')) return { route: 'reports', runId: null }
  if (raw.startsWith('/models')) return { route: 'models', runId: null }
  if (raw.startsWith('/users')) return { route: 'users', runId: null }
  return { route: 'overview', runId: null }
}

const TITLES = {
  overview: 'Overview',
  inspect: 'New inspection',
  results: 'Inspection results',
  history: 'Inspection history',
  analytics: 'Analytics',
  reports: 'Reports',
  models: 'Models',
  users: 'User accounts',
}

export default function App() {
  const [nav, setNav] = useState(parseHash)
  const [health, setHealth] = useState(null)
  const [models, setModels] = useState([])
  const [authReady, setAuthReady] = useState(false)
  const [user, setUser] = useState(null)
  const [loginNotice, setLoginNotice] = useState('')
  const [showChangePassword, setShowChangePassword] = useState(false)

  const authEnabled = Boolean(health?.auth_enabled)
  const isAdmin = !authEnabled || user?.role === 'admin'

  const refreshModelsAndHealth = useCallback(async () => {
    try {
      const [h, m] = await Promise.all([getHealth(), listModels()])
      setHealth(h)
      setModels(m)
      return h
    } catch {
      setHealth(null)
      return null
    }
  }, [])

  const handleForceLogout = useCallback((notice = 'Session expired. Sign in again.') => {
    setAuthToken('')
    setUser(null)
    setShowChangePassword(false)
    setLoginNotice(notice)
  }, [])

  useEffect(() => {
    setUnauthorizedHandler(() => handleForceLogout('Session expired. Sign in again.'))
    return () => setUnauthorizedHandler(null)
  }, [handleForceLogout])

  useEffect(() => {
    let active = true
    async function boot() {
      const h = await refreshModelsAndHealth()
      if (!active) return
      if (h?.auth_enabled) {
        const token = getAuthToken()
        if (token) {
          try {
            const me = await getCurrentUser()
            if (active) setUser(me)
          } catch {
            setAuthToken('')
            if (active) setUser(null)
          }
        }
      }
      if (active) setAuthReady(true)
    }
    boot()

    const onHashChange = () => setNav(parseHash())
    window.addEventListener('hashchange', onHashChange)
    return () => {
      active = false
      window.removeEventListener('hashchange', onHashChange)
    }
  }, [refreshModelsAndHealth])

  function navigate(href) {
    window.location.hash = href
  }

  async function handleAuthenticated(token, nextUser) {
    setAuthToken(token)
    setUser(nextUser)
    setLoginNotice('')
    await refreshModelsAndHealth()
    navigate('#/')
  }

  function handleLogout() {
    setAuthToken('')
    setUser(null)
    setShowChangePassword(false)
    setLoginNotice('')
    navigate('#/')
  }

  if (!authReady) {
    return (
      <div className="auth-shell">
        <div className="muted">Connecting to SurfInspect API...</div>
      </div>
    )
  }

  if (authEnabled && !user) {
    return <LoginPage notice={loginNotice} onAuthenticated={handleAuthenticated} />
  }

  let content = null
  if (nav.route === 'overview') {
    content = <OverviewPage models={models} onNavigate={navigate} />
  } else if (nav.route === 'inspect') {
    content = <InspectPage models={models} onNavigate={navigate} />
  } else if (nav.route === 'results') {
    content = <ResultsPage runId={nav.runId} onNavigate={navigate} />
  } else if (nav.route === 'history') {
    content = <HistoryPage onNavigate={navigate} canDelete={isAdmin} />
  } else if (nav.route === 'analytics') {
    content = <AnalyticsPage />
  } else if (nav.route === 'reports') {
    content = <ReportsPage onNavigate={navigate} />
  } else if (nav.route === 'models') {
    content = <ModelsPage models={models} onRefresh={refreshModelsAndHealth} canReload={isAdmin} />
  } else if (nav.route === 'users') {
    content =
      authEnabled && user?.role === 'admin' ? (
        <UsersPage currentUser={user} />
      ) : (
        <div className="alert alert-error">Administrator access is required to manage user accounts.</div>
      )
  }

  const headerActions =
    nav.route !== 'inspect' ? (
      <button type="button" className="btn btn-primary btn-sm" onClick={() => navigate('#/inspect')}>
        New inspection
      </button>
    ) : null

  return (
    <>
      <Layout
        activeRoute={nav.route === 'results' ? 'history' : nav.route}
        title={TITLES[nav.route] || 'SurfInspect'}
        health={health}
        authEnabled={authEnabled}
        user={user}
        onNavigate={navigate}
        onOpenChangePassword={() => setShowChangePassword(true)}
        onLogout={handleLogout}
        headerActions={headerActions}
      >
        {content}
      </Layout>

      {showChangePassword && (
        <ChangePasswordModal onClose={() => setShowChangePassword(false)} />
      )}
    </>
  )
}
