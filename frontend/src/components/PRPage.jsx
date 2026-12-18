import { AlertOctagon, AlertTriangle, Bot, CheckCircle2, ExternalLink, GitPullRequest, Info, Loader2, Send } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { assistPR, askAssistant, getPRJob, pollJob, startPRAnalysis } from '../api'
import { ALL_SMELL_LABELS, COLORS, SMELL_COLORS } from '../constants'
import Button from './Button'
import Progress from './Progress'
import { VerdictBadge } from './Verdict'
import { findingDetail } from '../verdict'

const SEVERITY = {
  error: { icon: AlertOctagon, color: COLORS.danger, label: 'Fix before merging' },
  warning: { icon: AlertTriangle, color: COLORS.warning, label: 'Should fix' },
  info: { icon: Info, color: COLORS.info, label: 'Heads-up' },
}

const CATEGORY = {
  introduced: { label: 'new in this PR', color: COLORS.danger },
  touched: { label: 'touched by this PR', color: COLORS.warning },
  existing: { label: 'already existed', color: COLORS.textMuted },
}

const inputStyle = { backgroundColor: COLORS.surface2, borderColor: COLORS.borderDefault, color: COLORS.textPrimary }

function Card({ children, className = '' }) {
  return (
    <section className={`rg-card rounded-lg border p-5 ${className}`} style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
      {children}
    </section>
  )
}

function Chat({ jobId, config }) {
  const [question, setQuestion] = useState('')
  const [log, setLog] = useState('')
  const [busy, setBusy] = useState(false)
  const [reply, setReply] = useState(null)
  const [error, setError] = useState(null)

  async function ask(e) {
    e.preventDefault()
    if (busy) return
    if (!question.trim() && !log.trim() && !jobId) return
    setBusy(true)
    setError(null)
    try {
      setReply(jobId ? await assistPR(jobId, question, log) : await askAssistant(question, log))
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const off = config && !config.ai_assistant

  return (
    <Card>
      <h2 className="mb-1 flex items-center gap-2 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>
        <Bot size={16} style={{ color: COLORS.accent }} /> PR assistant
      </h2>
      <p className="mb-3 text-xs" style={{ color: COLORS.textMuted }}>
        Paste a failing CI log, a merge error, or ask what blocks this PR. The assistant reads the diff and findings with read-only tools
        and suggests fixes; it never changes your repository.
      </p>
      {off && (
        <p className="mb-3 rounded-md border px-3 py-2 text-xs" style={{ borderColor: `${COLORS.warning}55`, color: COLORS.warning, backgroundColor: `${COLORS.warning}12` }}>
          The AI assistant is off on this server (set a free <code>GROQ_API_KEY</code>, <code>GEMINI_API_KEY</code> or <code>OPENROUTER_API_KEY</code>). The automatic checks above still work.
        </p>
      )}
      <form onSubmit={ask} className="space-y-3">
        <input
          type="text" value={question} onChange={(e) => setQuestion(e.target.value)} aria-label="Question for the assistant"
          placeholder={jobId ? 'e.g. Why can’t I merge this and how do I fix it?' : 'Describe the problem you hit while raising the PR'}
          className="w-full rounded-md border px-3 py-2 text-[13px] outline-none" style={inputStyle}
        />
        <textarea
          value={log} onChange={(e) => setLog(e.target.value)} rows={4} spellCheck={false} aria-label="Error or CI log"
          placeholder="Paste an error message / CI log / git output (optional)"
          className="w-full resize-y rounded-md border px-3 py-2 font-mono text-[12px] outline-none" style={inputStyle}
        />
        <Button type="submit" variant="primary" disabled={busy || off} className="flex items-center gap-1.5 font-semibold">
          {busy ? <><Loader2 size={14} className="animate-spin" />Thinking…</> : <><Send size={14} />Ask assistant</>}
        </Button>
      </form>
      {error && <p role="alert" className="mt-3 text-[13px]" style={{ color: COLORS.danger }}>{error}</p>}
      {reply && (
        <div className="mt-4 rounded-md border p-4" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface2 }}>
          {reply.answer ? (
            <pre className="whitespace-pre-wrap break-words font-sans text-[13px] leading-6" style={{ color: COLORS.textPrimary }}>{reply.answer}</pre>
          ) : (
            <p className="text-[13px]" style={{ color: COLORS.textSecondary }}>{reply.message || 'No answer.'}</p>
          )}
          {reply.steps?.length > 0 && (
            <p className="mt-3 text-[11px]" style={{ color: COLORS.textMuted }}>Looked at: {reply.steps.map((s) => `${s.tool}${s.input?.path ? `(${s.input.path})` : ''}`).join(', ')}</p>
          )}
        </div>
      )}
    </Card>
  )
}

function Results({ job, config }) {
  const { report, preflight, markdown, comment } = job.result
  const { pr, summary } = report
  const flagged = report.files.flatMap((f) => f.flagged)
  const inPr = flagged.filter((f) => f.category !== 'existing')
  const existing = flagged.filter((f) => f.category === 'existing')
  const [showExisting, setShowExisting] = useState(false)
  const [copied, setCopied] = useState(false)

  return (
    <div className="animate-fade-in space-y-5">
      <Card>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="text-[11px] uppercase tracking-wide" style={{ color: COLORS.textMuted }}>{pr.owner}/{pr.repo} · #{pr.number} · {pr.state}{pr.draft ? ' · draft' : ''}</div>
            <h2 className="mt-1 text-lg font-semibold" style={{ color: COLORS.textPrimary }}>{pr.title}</h2>
            <div className="mt-1 font-mono text-xs" style={{ color: COLORS.textSecondary }}>{pr.head_ref} → {pr.base_ref}{pr.mergeable_state ? ` · ${pr.mergeable_state}` : ''}</div>
          </div>
          <a href={pr.url} target="_blank" rel="noreferrer" className="flex items-center gap-1 text-xs" style={{ color: COLORS.accent }}>
            Open on GitHub <ExternalLink size={12} />
          </a>
        </div>
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[
            ['Python files analysed', summary.n_py_analyzed, COLORS.info],
            ['Smells introduced', summary.introduced, summary.introduced ? COLORS.danger : COLORS.success],
            ['Existing smells touched', summary.touched, summary.touched ? COLORS.warning : COLORS.success],
            ['Pre-existing (untouched)', summary.existing, COLORS.textMuted],
          ].map(([label, value, color]) => (
            <div key={label} className="rounded-[10px] border px-3 py-2" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface2 }}>
              <div className="text-xl font-semibold tabular-nums" style={{ color }}>{value}</div>
              <div className="text-[11px] uppercase tracking-wide" style={{ color: COLORS.textMuted }}>{label}</div>
            </div>
          ))}
        </div>
        {comment && (
          <p className="mt-3 text-xs" style={{ color: comment.posted ? COLORS.success : COLORS.textMuted }}>
            {comment.posted ? <>Report posted to the PR. <a href={comment.url} target="_blank" rel="noreferrer" style={{ color: COLORS.accent }}>View comment</a></> : `Comment not posted: ${comment.reason}`}
          </p>
        )}
      </Card>

      <Card>
        <h2 className="mb-3 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>Code smells in this PR</h2>
        {inPr.length === 0 ? (
          <p className="flex items-center gap-2 text-[13px]" style={{ color: COLORS.success }}><CheckCircle2 size={15} />This PR introduces no new code smells in its changed Python files.</p>
        ) : (
          <ul className="divide-y overflow-hidden rounded-[10px] border" style={{ borderColor: COLORS.borderDefault }}>
            {inPr.map((f) => <FindingRow key={`${f.file}:${f.smell}:${f.name}`} f={f} />)}
          </ul>
        )}
        {report.files.filter((f) => f.parse_error).map((f) => (
          <p key={f.path} className="mt-2 text-xs" style={{ color: COLORS.danger }}>{f.path}: could not parse — {f.error}</p>
        ))}
        {existing.length > 0 && (
          <div className="mt-4">
            <button type="button" onClick={() => setShowExisting(!showExisting)} className="text-xs underline" style={{ color: COLORS.textSecondary }}>
              {showExisting ? 'Hide' : 'Show'} {existing.length} pre-existing smell(s) in the same files
            </button>
            {showExisting && (
              <ul className="mt-2 divide-y overflow-hidden rounded-[10px] border" style={{ borderColor: COLORS.borderDefault }}>
                {existing.map((f) => <FindingRow key={`${f.file}:${f.smell}:${f.name}`} f={f} />)}
              </ul>
            )}
          </div>
        )}
        <p className="mt-3 text-[11px]" style={{ color: COLORS.textMuted }}>
          Model Score is the model&apos;s raw output, not a calibrated probability or an accuracy. Long Parameter List and Complex Method are rule-based.
        </p>
      </Card>

      <Card>
        <h2 className="mb-3 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>Pre-merge checks</h2>
        <ul className="space-y-2">
          {preflight.length === 0 && <li className="flex items-center gap-2 text-[13px]" style={{ color: COLORS.success }}><CheckCircle2 size={15} />Nothing blocking found.</li>}
          {preflight.map((item, i) => {
            const sev = SEVERITY[item.severity] ?? SEVERITY.info
            const Icon = sev.icon
            return (
              <li key={i} className="rounded-[10px] border px-3 py-2.5" style={{ borderColor: `${sev.color}44`, backgroundColor: `${sev.color}0f` }}>
                <div className="flex items-start gap-2">
                  <Icon size={15} className="mt-0.5 shrink-0" style={{ color: sev.color }} />
                  <div className="min-w-0 text-[13px]">
                    <div className="font-semibold" style={{ color: COLORS.textPrimary }}>{item.title}</div>
                    <div style={{ color: COLORS.textSecondary }}>{item.detail}</div>
                    {item.file && <div className="font-mono text-xs" style={{ color: COLORS.textMuted }}>{item.file}{item.line ? `:${item.line}` : ''}</div>}
                    {item.suggestion && <div className="mt-1 font-mono text-xs break-words" style={{ color: COLORS.accentHover }}>{item.suggestion}</div>}
                  </div>
                </div>
              </li>
            )
          })}
        </ul>
      </Card>

      <Chat jobId={job.id} config={config} />

      <Card>
        <div className="mb-2 flex items-center justify-between">
          <h2 className="text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>Report as a PR comment</h2>
          <Button
            variant="secondary" className="!py-1"
            onClick={() => { navigator.clipboard?.writeText(markdown); setCopied(true); setTimeout(() => setCopied(false), 1500) }}
          >
            {copied ? 'Copied' : 'Copy Markdown'}
          </Button>
        </div>
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded-md border p-3 font-mono text-[11px]" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface2, color: COLORS.textSecondary }}>{markdown}</pre>
      </Card>
    </div>
  )
}

function FindingRow({ f }) {
  const cat = CATEGORY[f.category] ?? CATEGORY.existing
  return (
    <li className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-[13px]" style={{ borderColor: COLORS.divider, backgroundColor: COLORS.surface }}>
      <span className="flex min-w-0 items-center gap-2">
        <span className="shrink-0 rounded-[4px] px-1.5 py-0.5 text-[10px] font-semibold uppercase" style={{ backgroundColor: COLORS.elevated, color: SMELL_COLORS[f.smell] }}>{ALL_SMELL_LABELS[f.smell] ?? f.label}</span>
        <span className="truncate font-mono" style={{ color: COLORS.textPrimary }}>{f.name}</span>
        <VerdictBadge verdict={f.verdict} />
        <span className="truncate text-xs" style={{ color: COLORS.textMuted }}>{f.file}:{f.line_start}</span>
      </span>
      <span className="flex shrink-0 items-center gap-2 text-xs">
        <span style={{ color: cat.color }}>{cat.label}</span>
        <span className="tabular-nums" style={{ color: COLORS.textSecondary }}>{findingDetail(f)}</span>
        <span className="rounded-full border px-2 py-0.5" style={{ borderColor: COLORS.borderStrong, color: COLORS.textSecondary }}>{f.refactoring}</span>
      </span>
    </li>
  )
}

export default function PRPage({ config }) {
  const [pr, setPr] = useState('')
  const [postComment, setPostComment] = useState(false)
  const [busy, setBusy] = useState(false)
  const [job, setJob] = useState(null)
  const [final, setFinal] = useState(null)
  const [error, setError] = useState(null)
  const abortRef = useRef(null)

  useEffect(() => () => abortRef.current?.abort(), [])

  async function run(e) {
    e.preventDefault()
    if (busy) return
    if (!pr.trim()) {
      setError('Enter a pull request URL such as https://github.com/owner/repo/pull/12')
      return
    }
    setBusy(true)
    setError(null)
    setFinal(null)
    setJob(null)
    const ctrl = new AbortController()
    abortRef.current = ctrl
    try {
      const { job_id: id } = await startPRAnalysis(pr.trim(), postComment)
      const done = await pollJob(getPRJob, id, { signal: ctrl.signal, onProgress: setJob })
      setFinal(done)
    } catch (err) {
      if (!ctrl.signal.aborted) setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="animate-fade-in mx-auto w-full max-w-5xl px-5 pb-12 pt-8 sm:px-8">
      <header className="mb-7 max-w-3xl">
        <div className="mb-4 inline-flex items-center gap-2 border-l-2 pl-3" style={{ borderColor: COLORS.accent }}>
          <GitPullRequest size={15} style={{ color: COLORS.accent }} />
          <span className="text-[11px] font-semibold uppercase" style={{ color: COLORS.textSecondary }}>Pull request review</span>
        </div>
        <h1 className="rg-gradient-text text-3xl font-semibold leading-tight sm:text-4xl">What smells did this PR add?</h1>
        <p className="mt-3 max-w-2xl text-[15px] leading-7" style={{ color: COLORS.textSecondary }}>
          Paste a GitHub pull request. RefactorGraph analyses only the changed Python files, separates smells the PR introduced from ones it merely
          touched, checks for merge and CI problems, and the assistant helps you fix them.
        </p>
      </header>

      <form onSubmit={run} className="rg-card mb-6 rounded-lg border p-5" style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault }}>
        <label htmlFor="pr-url" className="mb-1 block text-xs font-semibold uppercase" style={{ color: COLORS.textSecondary }}>Pull request</label>
        <div className="flex flex-col gap-3 sm:flex-row">
          <input
            id="pr-url" type="text" value={pr} onChange={(e) => setPr(e.target.value)} placeholder="https://github.com/owner/repo/pull/12  or  owner/repo#12"
            className="w-full min-w-0 rounded-md border px-3 py-2 font-mono text-[13px] outline-none" style={inputStyle}
          />
          <Button type="submit" variant="primary" disabled={busy} className="flex shrink-0 items-center justify-center font-semibold">
            {busy ? <span className="flex items-center gap-1.5"><Loader2 size={14} className="animate-spin" />Analyzing…</span> : 'Analyze PR'}
          </Button>
        </div>
        {config?.pr_comments && (
          <label className="mt-3 flex items-center gap-2 text-xs" style={{ color: COLORS.textSecondary }}>
            <input type="checkbox" checked={postComment} onChange={(e) => setPostComment(e.target.checked)} />
            Also post the report as a comment on the PR (uses the server&apos;s GitHub token)
          </label>
        )}
        {busy && <div className="mt-4"><Progress done={job?.progress?.done} total={job?.progress?.total} label={job?.progress?.current || (job?.progress?.total ? 'finishing up…' : 'fetching pull request…')} /></div>}
        {error && <p role="alert" className="mt-4 rounded-md border px-4 py-2.5 text-[13px]" style={{ borderColor: COLORS.dangerBorder, backgroundColor: COLORS.dangerBg, color: COLORS.danger }}>{error}</p>}
      </form>

      {final ? <Results job={final} config={config} /> : !busy && <Chat jobId={null} config={config} />}
    </main>
  )
}
