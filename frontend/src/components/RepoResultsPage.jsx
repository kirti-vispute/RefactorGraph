import { AlertTriangle, Box, Braces, CheckCircle2, FileCode2, FunctionSquare, GitBranch, ListChecks, Ruler, ShieldCheck } from 'lucide-react'
import { useMemo, useState } from 'react'
import { ALL_SMELL_LABELS, COLORS, SMELL_COLORS } from '../constants'
import Button from './Button'
import ImportGraph from './ImportGraph'
import RepoTree from './RepoTree'
import { VerdictBadge } from './Verdict'
import { findingDetail } from '../verdict'

const TABS = [
  { id: 'explorer', label: 'Syntax tree' },
  { id: 'deps', label: 'Dependencies' },
  { id: 'findings', label: 'Findings' },
]

function Stat({ label, value, icon: Icon, accent, delay = 0 }) {
  return (
    <div className="rg-card relative animate-[fadeInUp_0.4s_ease-out_both] overflow-hidden rounded-[10px] border px-4 py-3" style={{ backgroundColor: COLORS.surface, borderColor: COLORS.borderDefault, animationDelay: `${delay}ms` }}>
      <div className="absolute inset-x-0 top-0 h-[2px]" style={{ backgroundColor: accent, opacity: 0.7 }} />
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="text-xl font-semibold tabular-nums" style={{ color: COLORS.textPrimary }}>{value}</div>
          <div className="mt-0.5 text-[11px] font-medium uppercase tracking-wide" style={{ color: COLORS.textMuted }}>{label}</div>
        </div>
        <Icon size={16} className="mt-0.5 shrink-0 opacity-70" style={{ color: accent }} />
      </div>
    </div>
  )
}

function Integrity({ integrity, summary }) {
  const ok = integrity.ok
  return (
    <div
      className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-[10px] border px-4 py-3 text-[13px]"
      style={{ borderColor: ok ? `${COLORS.success}55` : COLORS.dangerBorder, backgroundColor: ok ? `${COLORS.success}12` : COLORS.dangerBg, color: ok ? COLORS.success : COLORS.danger }}
    >
      {ok ? <ShieldCheck size={16} /> : <AlertTriangle size={16} />}
      <strong className="font-semibold">
        {ok ? `Syntax tree verified for ${integrity.files_checked} files` : `Syntax tree mismatch in ${integrity.files_checked - integrity.files_ok} of ${integrity.files_checked} files`}
      </strong>
      <span style={{ color: COLORS.textSecondary }}>
        Every class and function was counted three independent ways (flat AST walk, scope-aware tree, model graph) and they {ok ? 'agree' : 'do not all agree'}.
        {summary.n_parse_errors > 0 && ` ${summary.n_parse_errors} file(s) could not be parsed (listed in Findings).`}
      </span>
    </div>
  )
}

function SmellBadge({ f }) {
  return (
    <span className="shrink-0 rounded-[4px] px-1.5 py-0.5 text-[10px] font-semibold uppercase" style={{ backgroundColor: COLORS.elevated, color: SMELL_COLORS[f.smell] }}>
      {f.label}
    </span>
  )
}

export default function RepoResultsPage({ overview, onOpenFile, onReset, openingPath }) {
  const [tab, setTab] = useState('explorer')
  const [selectedPath, setSelectedPath] = useState(null)
  const { summary, meta } = overview
  const filesByPath = useMemo(() => new Map(overview.files.map((f) => [f.path, f])), [overview.files])
  const selected = selectedPath ? filesByPath.get(selectedPath) : null
  const errors = overview.files.filter((f) => f.status !== 'ok')

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 border-b px-6 py-3 backdrop-blur" style={{ backgroundColor: `${COLORS.bg}f2`, borderColor: COLORS.borderDefault, boxShadow: '0 4px 24px rgba(0,0,0,0.3)' }}>
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: COLORS.accent, boxShadow: `0 0 10px ${COLORS.glowAccentStrong}` }} />
            <div className="min-w-0">
              <div className="text-[11px] font-medium uppercase tracking-[0.08em]" style={{ color: COLORS.textMuted }}>RefactorGraph · Repository</div>
              <h1 className="truncate text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>
                {meta.name}{meta.ref ? <span className="font-normal" style={{ color: COLORS.textMuted }}> @ {meta.ref}</span> : null}
              </h1>
            </div>
          </div>
          <Button variant="secondary" onClick={onReset} className="!py-1.5 shrink-0">Analyze Another Repository</Button>
        </div>
      </header>

      <div className="animate-fade-in mx-auto max-w-6xl space-y-6 px-6 py-8">
        {meta.description && <p className="text-[13px]" style={{ color: COLORS.textSecondary }}>{meta.description}</p>}

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
          <Stat label="Files" value={summary.n_files_analyzed} icon={FileCode2} accent={COLORS.accent} delay={0} />
          <Stat label="Classes" value={summary.n_classes} icon={Box} accent={COLORS.info} delay={30} />
          <Stat label="Methods" value={summary.n_methods} icon={FunctionSquare} accent={COLORS.info} delay={60} />
          <Stat label="Functions" value={summary.n_functions} icon={Braces} accent={COLORS.info} delay={90} />
          <Stat label="Lines" value={summary.total_loc.toLocaleString()} icon={ListChecks} accent={COLORS.textMuted} delay={120} />
          <Stat label="Import links" value={summary.n_import_edges} icon={GitBranch} accent={COLORS.textMuted} delay={150} />
          <Stat label="Model smells" value={summary.n_model_detected} icon={AlertTriangle} accent={summary.n_model_detected ? COLORS.danger : COLORS.success} delay={180} />
          <Stat label="Rule smells" value={summary.n_rule_detected} icon={Ruler} accent={summary.n_rule_detected ? COLORS.warning : COLORS.success} delay={210} />
        </div>

        {summary.n_model_detected > 0 || summary.n_metric_only > 0 ? (
          <p className="text-xs" style={{ color: COLORS.textMuted }}>
            Metric cross-check of the model flags: <b style={{ color: COLORS.success }}>{summary.n_model_confirmed ?? 0}</b> confirmed,{' '}
            <b style={{ color: COLORS.warning }}>{summary.n_model_unconfirmed ?? 0}</b> lower confidence (metrics below the definition)
            {summary.n_metric_only > 0 && <>, plus <b style={{ color: COLORS.info }}>{summary.n_metric_only}</b> found by metrics only</>}.
          </p>
        ) : null}

        <Integrity integrity={overview.integrity} summary={summary} />

        {(summary.truncated || overview.skipped.length > 0 || summary.n_py_found > summary.n_files_analyzed) && (
          <p className="rounded-md border px-4 py-2.5 text-[13px]" style={{ borderColor: `${COLORS.warning}55`, backgroundColor: `${COLORS.warning}12`, color: COLORS.warning }}>
            Analysed {summary.n_files_analyzed} of {summary.n_py_found} Python files found.
            {summary.truncated ? ' The server\'s file/size limit was reached, so the rest were skipped.' : ''}
            {overview.skipped.length > 0 && ` Skipped: ${overview.skipped.slice(0, 3).map((s) => `${s.path} (${s.reason})`).join('; ')}${overview.skipped.length > 3 ? '…' : ''}`}
          </p>
        )}

        <div role="tablist" className="flex gap-1 border-b" style={{ borderColor: COLORS.borderDefault }}>
          {TABS.map((t) => (
            <button
              key={t.id} role="tab" type="button" aria-selected={tab === t.id} onClick={() => setTab(t.id)}
              className="-mb-px border-b-2 px-4 py-2 text-[13px] font-medium transition-colors"
              style={{ borderColor: tab === t.id ? COLORS.accent : 'transparent', color: tab === t.id ? COLORS.textPrimary : COLORS.textMuted }}
            >
              {t.label}
            </button>
          ))}
        </div>

        {tab === 'explorer' && (
          <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
            <div className="max-h-[560px] overflow-auto rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
              <RepoTree tree={overview.tree} selectedPath={selectedPath} onSelect={(n) => setSelectedPath(n.path)} />
            </div>
            <FilePanel file={selected} onOpen={onOpenFile} opening={openingPath === selected?.path} />
          </div>
        )}

        {tab === 'deps' && (
          <div className="space-y-4">
            <ImportGraph files={overview.files} edges={overview.import_edges} selectedPath={selectedPath} onSelect={setSelectedPath} />
            <div className="grid gap-4 md:grid-cols-2">
              <FilePanel file={selected} onOpen={onOpenFile} opening={openingPath === selected?.path} />
              <div className="rounded-[10px] border p-4" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
                <h3 className="mb-2 text-[13px] font-semibold" style={{ color: COLORS.textPrimary }}>External dependencies</h3>
                <div className="flex flex-wrap gap-1.5">
                  {overview.external_imports.length === 0 && <span className="text-xs" style={{ color: COLORS.textMuted }}>None detected.</span>}
                  {overview.external_imports.slice(0, 40).map((e) => (
                    <span key={e.name} className="rounded-full border px-2 py-0.5 font-mono text-[11px]" style={{ borderColor: COLORS.borderDefault, color: e.kind === 'third_party' ? COLORS.info : COLORS.textMuted }} title={`${e.kind.replace('_', '-')} · ${e.count} import(s)`}>
                      {e.name}
                    </span>
                  ))}
                </div>
                <p className="mt-2 text-[11px]" style={{ color: COLORS.textMuted }}>Blue = third-party packages; grey = Python standard library.</p>
              </div>
            </div>
          </div>
        )}

        {tab === 'findings' && (
          <div className="space-y-5">
            <section>
              <h2 className="mb-2 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>Top findings</h2>
              <ul className="divide-y overflow-hidden rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
                {overview.top_findings.length === 0 && (
                  <li className="flex items-center gap-2 px-4 py-4 text-[13px]" style={{ color: COLORS.success }}><CheckCircle2 size={15} />No code smells detected.</li>
                )}
                {overview.top_findings.map((f) => (
                  <li key={`${f.file}:${f.smell}:${f.name}:${f.line_start}`} style={{ borderColor: COLORS.divider }}>
                    <button type="button" onClick={() => onOpenFile(f.file)} className="flex w-full flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-left text-[13px] transition-colors hover:bg-[#1d222c]">
                      <span className="flex min-w-0 items-center gap-2">
                        <SmellBadge f={f} />
                        <span className="truncate font-mono" style={{ color: COLORS.textPrimary }}>{f.name}</span>
                        <VerdictBadge verdict={f.verdict} />
                        <span className="truncate text-xs" style={{ color: COLORS.textMuted }}>{f.file}:{f.line_start}</span>
                      </span>
                      <span className="shrink-0 font-mono text-xs tabular-nums" style={{ color: COLORS.textSecondary }}>
                        {findingDetail(f)}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
              <p className="mt-2 text-[11px]" style={{ color: COLORS.textMuted }}>
                Model Score is the model&apos;s raw output, not a calibrated probability or an accuracy. Rule-based findings show the measured value.
              </p>
            </section>

            {overview.hotspots.length > 0 && (
              <section>
                <h2 className="mb-2 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>Hotspot files</h2>
                <ul className="grid gap-2 sm:grid-cols-2">
                  {overview.hotspots.map((h) => (
                    <li key={h.path}>
                      <button type="button" onClick={() => setSelectedPath(h.path) || setTab('explorer')} className="rg-card flex w-full items-center justify-between rounded-[10px] border px-3 py-2 text-left text-[13px]" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
                        <span className="truncate font-mono" style={{ color: COLORS.textPrimary }}>{h.path}</span>
                        <span className="ml-2 shrink-0 text-xs font-semibold" style={{ color: COLORS.danger }}>{h.n_flagged}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {errors.length > 0 && (
              <section>
                <h2 className="mb-2 text-[15px] font-semibold" style={{ color: COLORS.danger }}>Files that could not be analysed ({errors.length})</h2>
                <ul className="divide-y overflow-hidden rounded-[10px] border" style={{ borderColor: COLORS.dangerBorder, backgroundColor: COLORS.surface }}>
                  {errors.map((f) => (
                    <li key={f.path} className="px-4 py-2 text-[13px]" style={{ borderColor: COLORS.divider }}>
                      <span className="font-mono" style={{ color: COLORS.textPrimary }}>{f.path}</span>
                      <span className="ml-2 text-xs" style={{ color: COLORS.textMuted }}>{f.error}</span>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function FilePanel({ file, onOpen, opening }) {
  if (!file) {
    return (
      <div className="flex min-h-[140px] items-center justify-center rounded-[10px] border px-4 text-center text-[13px]" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface, color: COLORS.textMuted }}>
        Select a file to see its details.
      </div>
    )
  }
  const ok = file.status === 'ok'
  return (
    <div className="rounded-[10px] border p-4" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
      <div className="break-all font-mono text-[13px] font-semibold" style={{ color: COLORS.textPrimary }}>{file.path}</div>
      {ok ? (
        <>
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs" style={{ color: COLORS.textSecondary }}>
            <span>{file.loc} lines</span><span>{file.n_classes} classes</span><span>{file.n_methods} methods</span><span>{file.n_functions} functions</span>
          </div>
          <div className="mt-3 flex flex-wrap gap-1.5">
            {Object.entries(file.smells).filter(([, n]) => n > 0).map(([s, n]) => (
              <span key={s} className="rounded-full px-2 py-0.5 text-[11px] font-semibold" style={{ backgroundColor: `${SMELL_COLORS[s]}26`, color: SMELL_COLORS[s] }}>{n} × {ALL_SMELL_LABELS[s]}</span>
            ))}
            {file.n_flagged === 0 && <span className="text-xs" style={{ color: COLORS.success }}>No smells flagged.</span>}
          </div>
          <Button variant="primary" className="mt-4 w-full font-semibold" disabled={opening} onClick={() => onOpen(file.path)}>
            {opening ? 'Opening…' : 'Open full analysis & graph'}
          </Button>
        </>
      ) : (
        <p className="mt-2 text-xs" style={{ color: COLORS.danger }}>{file.status === 'parse_error' ? 'Parse error: ' : ''}{file.error}</p>
      )}
    </div>
  )
}
