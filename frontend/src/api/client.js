/**
 * Typed-style REST and SSE client for the SurfInspect V0.1 FastAPI backend.
 */

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api/v1').replace(/\/$/, '')
const TOKEN_KEY = 'surfinspect_access_token'
let unauthorizedHandler = null

export function setUnauthorizedHandler(handler) {
  unauthorizedHandler = handler
}

export function getAuthToken() {
  try {
    return window.localStorage.getItem(TOKEN_KEY) || ''
  } catch {
    return ''
  }
}

export function setAuthToken(token) {
  try {
    if (token) {
      window.localStorage.setItem(TOKEN_KEY, token)
    } else {
      window.localStorage.removeItem(TOKEN_KEY)
    }
  } catch {
    // Ignore storage quota / privacy mode errors
  }
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers || {})
  const token = getAuthToken()
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  })

  if (res.status === 204) {
    return null
  }

  const contentType = res.headers.get('content-type') || ''
  const isJson = contentType.includes('application/json')
  const body = isJson ? await res.json().catch(() => null) : await res.text().catch(() => '')

  if (!res.ok) {
    if (res.status === 401 && path !== '/auth/login' && unauthorizedHandler) {
      unauthorizedHandler()
    }
    const message =
      (body && typeof body === 'object' && (body.detail || body.message)) ||
      `Request failed with status ${res.status}`
    const error = new Error(message)
    error.status = res.status
    throw error
  }
  return body
}

export function getHealth() {
  return request('/health')
}

export function listModels() {
  return request('/models')
}

export function reloadModel(modelId) {
  return request(`/models/${encodeURIComponent(modelId)}/reload`, { method: 'POST' })
}

export function login(username, password) {
  return request('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
}

export function getCurrentUser() {
  return request('/auth/me')
}

export function changePassword(currentPassword, newPassword) {
  return request('/auth/change-password', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      current_password: currentPassword,
      new_password: newPassword,
    }),
  })
}

export function listUsers() {
  return request('/users')
}

export function createUser({ username, fullName, password, role }) {
  return request('/users', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      username,
      full_name: fullName,
      password,
      role,
    }),
  })
}

export function updateUser(userId, payload) {
  return request(`/users/${encodeURIComponent(userId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function listInspections({ status, modelId, limit = 50, offset = 0 } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  if (status) params.set('status', status)
  if (modelId) params.set('model_id', modelId)
  return request(`/inspections?${params.toString()}`)
}

export function getInspection(runId) {
  return request(`/inspections/${encodeURIComponent(runId)}`)
}

export function deleteInspection(runId) {
  return request(`/inspections/${encodeURIComponent(runId)}`, { method: 'DELETE' })
}

export function runSingleInspection({ file, modelIds, params = {}, label = '' }) {
  const form = new FormData()
  form.append('file', file)
  form.append('model_ids', JSON.stringify(modelIds))
  form.append('params', JSON.stringify(params))
  form.append('label', label)
  return request('/inspect/single', { method: 'POST', body: form })
}

export function startBatchInspection({ files, modelIds, params = {}, label = '' }) {
  const form = new FormData()
  for (const file of files) {
    form.append('files', file)
  }
  form.append('model_ids', JSON.stringify(modelIds))
  form.append('params', JSON.stringify(params))
  form.append('label', label)
  return request('/inspect/batch', { method: 'POST', body: form })
}

export function cancelBatchInspection(runId) {
  return request(`/inspect/batch/${encodeURIComponent(runId)}/cancel`, { method: 'POST' })
}

export function subscribeBatchStream(runId, { onEvent, onError, signal }) {
  const url = `${API_BASE}/inspect/batch/${encodeURIComponent(runId)}/stream`
  const token = getAuthToken()

  fetch(url, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    signal,
  })
    .then(async (res) => {
      if (!res.ok || !res.body) {
        throw new Error(`Stream unavailable (HTTP ${res.status})`)
      }
      const reader = res.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const parts = buffer.split('\n\n')
        buffer = parts.pop() || ''
        for (const chunk of parts) {
          const line = chunk.split('\n').find((l) => l.startsWith('data: '))
          if (!line) continue
          try {
            const evt = JSON.parse(line.slice(6))
            onEvent?.(evt)
          } catch {
            // Skip malformed frames
          }
        }
      }
    })
    .catch((err) => {
      if (err?.name === 'AbortError') return
      onError?.(err)
    })
}

export function updateImageReview(runId, imageId, { reviewStatus, reviewNote = '' }) {
  return request(
    `/inspections/${encodeURIComponent(runId)}/images/${encodeURIComponent(imageId)}/review`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        review_status: reviewStatus,
        review_note: reviewNote || null,
      }),
    },
  )
}

export function getAnalyticsSummary() {
  return request('/analytics/summary')
}

export function getAnalyticsModels() {
  return request('/analytics/models')
}

export function listReports({ runId, limit = 50 } = {}) {
  const params = new URLSearchParams({ limit: String(limit) })
  if (runId) params.set('run_id', runId)
  return request(`/reports?${params.toString()}`)
}

export function generateReport(runId, format = 'pdf', imageId = null) {
  const params = new URLSearchParams({ format })
  if (imageId) params.set('image_id', imageId)
  return request(`/inspections/${encodeURIComponent(runId)}/reports?${params.toString()}`, {
    method: 'POST',
  })
}

export async function downloadReport(downloadUrl, filename) {
  const headers = new Headers()
  const token = getAuthToken()
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }
  const res = await fetch(downloadUrl, { headers })
  if (!res.ok) {
    if (res.status === 401 && unauthorizedHandler) {
      unauthorizedHandler()
    }
    throw new Error(`Could not download report (HTTP ${res.status}).`)
  }
  const blob = await res.blob()
  const objectUrl = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = objectUrl
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(objectUrl)
}
