import { FolderGit2, GitBranch, Loader2, Upload } from 'lucide-react'
import { useRef, useState } from 'react'
import { COLORS } from '../constants'
import Button from './Button'
import Progress from './Progress'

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
      setLocalError(`That archive is over the ${limits.max_zip_mb} MB limit.`)
      return
    }
    setLocalError(null)
    onZip(file)
  }

  const shownError = localError || error

  return (
    <main className="animate-fade-in mx-auto w-full max-w-5xl px-5 pb-12 pt-8 sm:px-8">
      <header className="mb-7 max-w-3xl">
        <div className="mb-4 inline-flex items-center gap-2 border-l-2 pl-3" style={{ borderColor: COLORS.accent }}>
          <FolderGit2 size={15} style={{ color: COLORS.accent }} />
          <span className="text-[11px] font-semibold uppercase" style={{ color: COLORS.textSecondary }}>Repository analysis</span>
        </div>
        <h1 className="rg-gradient-text text-3xl font-semibold leading-tight sm:text-4xl">Map a whole codebase</h1>
        <p className="mt-3 max-w-2xl text-[15px] leading-7" style={{ color: COLORS.textSecondary }}>
          Connect a GitHub repository or upload a ZIP. Every Python file is parsed into a verified syntax tree, import
          dependencies are resolved across modules, and each file gets the same smell analysis as the single-file view.
        </p>
      </header>

      <div className="grid gap-5 md:grid-cols-2">
        <form onSubmit={submitGithub} className="rg-card rounded-lg border p-5" style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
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

        <div className="rg-card flex flex-col rounded-lg border p-5" style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
          <h2 className="mb-1 flex items-center gap-2 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>
            <Upload size={16} style={{ color: COLORS.accent }} /> Upload a ZIP
          </h2>
          <p className="mb-4 text-xs" style={{ color: COLORS.textMuted }}>
            Nothing is extracted to disk. Up to {limits?.max_zip_mb ?? 100} MB and {limits?.max_files ?? 400} Python files per run;
            virtualenvs, node_modules and build folders are skipped.
          </p>
          <button
            type="button" disabled={busy} onClick={() => fileRef.current?.click()}
            className="rg-dropzone flex flex-1 flex-col items-center justify-center gap-2 rounded-md border border-dashed px-4 py-8 text-[13px] transition-colors disabled:opacity-50"
            style={{ borderColor: COLORS.borderStrong, color: COLORS.textSecondary }}
          >
            <Upload size={20} style={{ color: COLORS.accent }} />
            Choose a .zip of your project
          </button>
          <input ref={fileRef} type="file" accept=".zip,application/zip" onChange={pickZip} className="hidden" aria-label="Upload repository ZIP" />
        </div>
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
    </main>
  )
}
