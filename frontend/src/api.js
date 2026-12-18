const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

// Thrown for both HTTP-error responses and network failures so callers can
// branch on a single error type; `.status` is null for network errors.
export class ApiError extends Error {
  constructor(message, status = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request(path, init) {
  let res
  try {
    res = await fetch(`${API_BASE}${path}`, init)
  } catch {
    throw new ApiError('Could not reach the analysis server. Is the backend running?')
  }

  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status}).`
    try {
      const body = await res.json()
      if (typeof body?.detail === 'string') detail = body.detail
    } catch {
      // response body wasn't JSON; keep the generic message
    }
    throw new ApiError(detail, res.status)
  }

  return res.json()
}

const postJson = (path, body) =>
  request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export function analyzeCode(source, filename) {
  return postJson('/analyze', { source, filename })
}

export const getConfig = () => request('/config')

// --- repository analysis (background jobs, polled) -------------------------
export const startRepoZip = (file) =>
  request(`/repo/upload?name=${encodeURIComponent(file.name)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/zip' },
    body: file,
  })
export const startRepoGithub = (repo, ref) => postJson('/repo/github', { repo, ref: ref || null })
export const getRepoJob = (id) => request(`/repo/jobs/${encodeURIComponent(id)}`)
export const getRepoFile = (id, path) =>
  request(`/repo/jobs/${encodeURIComponent(id)}/file?path=${encodeURIComponent(path)}`)

// --- pull requests ----------------------------------------------------------
export const startPRAnalysis = (pr, postComment = false) => postJson('/pr/analyze', { pr, post_comment: postComment })
export const getPRJob = (id) => request(`/pr/jobs/${encodeURIComponent(id)}`)
export const assistPR = (id, question, errorLog) =>
  postJson(`/pr/jobs/${encodeURIComponent(id)}/assist`, { question: question || null, error_log: errorLog || null })
export const askAssistant = (question, errorLog) =>
  postJson('/assistant', { question: question || null, error_log: errorLog || null })

/**
 * Poll a job until it finishes. `fetchJob` is getRepoJob / getPRJob.
 * Resolves with the finished job; rejects with ApiError if the job failed.
 * `signal` (AbortSignal) stops polling when the page is left.
 */
export async function pollJob(fetchJob, id, { onProgress, signal, intervalMs = 1200 } = {}) {
  for (;;) {
    if (signal?.aborted) throw new ApiError('Cancelled.')
    const job = await fetchJob(id)
    onProgress?.(job)
    if (job.status === 'done') return job
    if (job.status === 'error') throw new ApiError(job.error || 'Analysis failed.')
    await new Promise((r) => setTimeout(r, intervalMs))
  }
}
