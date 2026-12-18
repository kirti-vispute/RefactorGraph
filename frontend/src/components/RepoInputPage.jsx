import { GitBranch, Loader2, Upload } from 'lucide-react'
import { useRef, useState } from 'react'
import { COLORS } from '../constants'
import Button from './Button'
import Progress from './Progress'

const EXAMPLES = ['pallets/itsdangerous', 'pallets/click']
const fmtMb = (mb) => (mb >= 1024 ? `${+(mb / 1024).toFixed(1)} GB` : `${mb} MB`)

const inputStyle = { backgroundColor: COLORS.surface2, borderColor: COLORS.borderDefault, color: COLORS.textPrimary }

function focusRing(e) {
  e.target.style.borderColor = COLORS.accent
  e.target.style.boxShadow = `0 0 0 3px ${COLORS.glowAccent}`
}
function blurRing(e) {
  e.target.style.borderColor = COLORS.borderDefault
  e.target.style.boxShadow = 'none'
}

export default function RepoInputPage({ onGithub, onZip, busy, job, error, limits }) {
  const [repo, setRepo] = useState('')
  const [ref, setRef] = useState('')
  const [localError, setLocalError] = useState(null)
  const fileRef = useRef(null)

  function submitGithub(e) {
    e.preventDefault()
    if (busy) return
    if (!repo.trim()) {
      setLocalError('Enter a GitHub repository, e.g. owner/repo or a github.com URL.')
      return
    }
    setLocalError(null)
    onGithub(repo.trim(), ref.trim())
  }

  function pickZip(e) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.zip')) {
      setLocalError(`"${file.name}" is not a .zip file.`)
      return
    }
    if (limits && file.size > limits.max_zip_mb * 1024 * 1024) {
      setLocalError(`That archive is over the ${fmtMb(limits.max_zip_mb)} limit.`)
      return
    }
    setLocalError(null)
    onZip(file)
  }

  const shownError = localError || error

  return (
    <main className="animate-fade-in mx-auto w-full max-w-6xl px-5 pb-16 sm:px-8">
      <div className="pt-8 lg:grid lg:min-h-[calc(100vh-130px)] lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:items-center lg:gap-14 lg:pt-0">
        <header className="mb-8 max-w-xl lg:mb-0">
          <p className="rg-eyebrow mb-5 flex items-center gap-2">
            <span className="h-px w-6" style={{ backgroundColor: COLORS.accent }} />
            Repository analysis
          </p>
          <h1 className="rg-display text-[44px] sm:text-6xl lg:text-[68px]">Map a whole <em>codebase</em></h1>
          <p className="mt-5 max-w-md text-[16px] leading-7" style={{ color: COLORS.textSecondary }}>
            Connect a GitHub repository or upload a ZIP. Every Python file is parsed, imports are resolved across modules, and each file gets the same smell analysis as the single-file view.
          </p>
          <div className="mt-6 flex flex-wrap items-center gap-2 text-[12px]" style={{ color: COLORS.textMuted }}>
            Try
            {EXAMPLES.map((ex) => (
              <button key={ex} type="button" onClick={() => setRepo(ex)} className="rounded-full border px-3 py-1 font-mono transition-colors hover:border-[color:var(--accent)] hover:text-[color:var(--accent)]" style={{ borderColor: COLORS.borderStrong, color: COLORS.textSecondary }}>{ex}</button>
            ))}
          </div>
        </header>

        <div className="space-y-4">
        <form onSubmit={submitGithub} className="rg-card rounded-[14px] border p-5" style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
          <h2 className="mb-1 flex items-center gap-2 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>
            <GitBranch size={16} style={{ color: COLORS.accent }} /> From GitHub
          </h2>
          <p className="mb-4 text-xs" style={{ color: COLORS.textMuted }}>Public repositories. Private ones work when the server has a GitHub token.</p>
          <label htmlFor="repo-ref" className="mb-1 block text-xs font-semibold uppercase" style={{ color: COLORS.textSecondary }}>Repository</label>
          <input
            id="repo-ref" type="text" value={repo} onChange={(e) => setRepo(e.target.value)} placeholder="owner/repo or https://github.com/owner/repo"
            className="mb-3 w-full rounded-md border px-3 py-2 font-mono text-[13px] outline-none" style={inputStyle} onFocus={focusRing} onBlur={blurRing}
          />
          <label htmlFor="repo-branch" className="mb-1 block text-xs font-semibold uppercase" style={{ color: COLORS.textSecondary }}>Branch / tag / commit (optional)</label>
          <input
            id="repo-branch" type="text" value={ref} onChange={(e) => setRef(e.target.value)} placeholder="default branch"
            className="mb-4 w-full rounded-md border px-3 py-2 font-mono text-[13px] outline-none" style={inputStyle} onFocus={focusRing} onBlur={blurRing}
          />
          <Button type="submit" variant="primary" disabled={busy} className="flex w-full items-center justify-center font-semibold">
            {busy ? <span className="flex items-center gap-1.5"><Loader2 size={14} className="animate-spin" />Analyzing repository…</span> : 'Analyze repository'}
          </Button>
        </form>

        <div className="rg-card flex flex-col rounded-[14px] border p-5" style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
          <h2 className="mb-1 flex items-center gap-2 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>
            <Upload size={16} style={{ color: COLORS.accent }} /> Upload a ZIP
          </h2>
          <p className="mb-4 text-xs" style={{ color: COLORS.textMuted }}>
            Nothing is extracted to disk. Up to {fmtMb(limits?.max_zip_mb ?? 1024)} and {limits?.max_files ?? 400} Python files per run;
            virtualenvs, node_modules and build folders are skipped.
          </p>
          <button
            type="button" disabled={busy} onClick={() => fileRef.current?.click()}
            className="rg-dropzone flex flex-1 flex-col items-center justify-center gap-2 rounded-md border border-dashed px-4 py-6 text-[13px] transition-colors disabled:opacity-50"
            style={{ borderColor: COLORS.borderStrong, color: COLORS.textSecondary }}
          >
            <Upload size={20} style={{ color: COLORS.accent }} />
            Choose a .zip of your project
          </button>
          <input ref={fileRef} type="file" accept=".zip,application/zip" onChange={pickZip} className="hidden" aria-label="Upload repository ZIP" />
        </div>

      {busy && (
        <div className="mt-5 rounded-lg border p-4" style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
          <Progress done={job?.progress?.done} total={job?.progress?.total} label={job?.progress?.current || (job ? 'queued…' : 'starting…')} />
          <p className="mt-2 text-xs" style={{ color: COLORS.textMuted }}>
            The model embeds every method on CPU, so large repositories take a while. You can leave this page open.
          </p>
        </div>
      )}

      {shownError && (
        <p role="alert" className="mt-5 rounded-md border px-4 py-2.5 text-[13px]" style={{ borderColor: COLORS.dangerBorder, backgroundColor: COLORS.dangerBg, color: COLORS.danger }}>
          {shownError}
        </p>
      )}
      </div>
    </div>
    </main>
  )
}
