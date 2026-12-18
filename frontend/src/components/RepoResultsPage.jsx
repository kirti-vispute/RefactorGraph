import { AlertTriangle, ShieldCheck } from 'lucide-react'
import { useMemo, useState } from 'react'
import { COLORS } from '../constants'
import Button from './Button'
import FileDetail from './FileDetail'
import FindingsList from './FindingsList'
import RepoGraph from './RepoGraph'
import RepoOverview from './RepoOverview'
import RepoTree from './RepoTree'

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'graph', label: 'Dependency graph' },
  { id: 'findings', label: 'Findings' },
  { id: 'explorer', label: 'Syntax tree' },
]

function Integrity({ integrity, summary }) {
  if (integrity.ok) {
    return (
      <span className="inline-flex items-center gap-1" style={{ color: COLORS.success }} title="Every class and function was counted three independent ways (flat AST walk, scope-aware tree, model graph) and they agree.">
        <ShieldCheck size={13} />syntax tree verified
      </span>
    )
  }
  return (
    <p className="flex flex-wrap items-center gap-2 rounded-[10px] border px-4 py-3 text-[13px]" style={{ borderColor: COLORS.dangerBorder, backgroundColor: COLORS.dangerBg, color: COLORS.danger }}>
      <AlertTriangle size={16} />
      <strong>Syntax tree mismatch in {integrity.files_checked - integrity.files_ok} of {integrity.files_checked} files</strong>
      <span style={{ color: COLORS.textSecondary }}>The three independent counts do not all agree{summary.n_parse_errors > 0 ? `; ${summary.n_parse_errors} file(s) could not be parsed` : ''}.</span>
    </p>
  )
}

export default function RepoResultsPage({ overview, onOpenFile, onReset, openingPath }) {
  const [tab, setTab] = useState('overview')
  const [selectedPath, setSelectedPath] = useState(null)
  const [moduleFilter, setModuleFilter] = useState('')
  const { summary, meta } = overview
  const filesByPath = useMemo(() => new Map(overview.files.map((f) => [f.path, f])), [overview.files])
  const selected = selectedPath ? filesByPath.get(selectedPath) : null
  const nodesById = useMemo(() => new Map(overview.graph.nodes.map((n) => [n.id, n])), [overview.graph.nodes])
  const moduleNames = useMemo(() => overview.report.modules.map((m) => m.module).sort(), [overview.report.modules])
  const detail = (
    <FileDetail
      file={selected} node={selected ? nodesById.get(selected.path) : null} findings={overview.findings} edges={overview.graph.edges}
      onOpen={onOpenFile} onSelect={(p) => p && setSelectedPath(p)} opening={openingPath === selected?.path}
    />
  )
  // clicking a file anywhere in the report selects it and shows it in the graph, where its drill-down lives
  const pickFile = (p) => { setSelectedPath(p); if (tab === 'overview') setTab('graph') }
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

        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs" style={{ color: COLORS.textSecondary }}>
          <span><b style={{ color: COLORS.textPrimary }}>{summary.n_files_analyzed}</b> files</span>
          <span><b style={{ color: COLORS.textPrimary }}>{summary.total_loc.toLocaleString()}</b> lines</span>
          <span><b style={{ color: COLORS.textPrimary }}>{summary.n_classes}</b> classes</span>
          <span><b style={{ color: COLORS.textPrimary }}>{summary.n_methods + summary.n_functions}</b> methods &amp; functions</span>
          <Integrity integrity={overview.integrity} summary={summary} />
        </div>

        {summary.n_py_found > summary.n_files_analyzed + summary.n_parse_errors && (
          <p className="rounded-md border px-4 py-2 text-[13px]" style={{ borderColor: `${COLORS.warning}55`, backgroundColor: `${COLORS.warning}12`, color: COLORS.warning }}>
            Analysed {summary.n_files_analyzed} of {summary.n_py_found} Python files; the rest hit a server limit (listed under Findings).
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

        {tab === 'overview' && <RepoOverview overview={overview} onSelectFile={pickFile} onModule={(m) => { setModuleFilter(m); setTab('findings') }} onSeeFindings={() => { setModuleFilter(''); setTab('findings') }} />}

        {tab === 'graph' && (
          <div className="space-y-4">
            <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
              <RepoGraph graph={overview.graph} selectedPath={selectedPath} onSelect={setSelectedPath} />
              {detail}
            </div>
            {overview.external_imports.length > 0 && (
              <details className="rounded-[10px] border px-4 py-3" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
                <summary className="cursor-pointer text-[13px] font-semibold" style={{ color: COLORS.textPrimary }}>
                  External packages <span className="font-normal" style={{ color: COLORS.textMuted }}>({overview.external_imports.length})</span>
                </summary>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {overview.external_imports.slice(0, 60).map((e) => (
                    <span key={e.name} className="rounded-full border px-2 py-0.5 font-mono text-[11px]" style={{ borderColor: COLORS.borderDefault, color: e.kind === 'third_party' ? COLORS.info : COLORS.textMuted }} title={`${e.kind.replace('_', '-')} · ${e.count} import(s)`}>
                      {e.name}
                    </span>
                  ))}
                </div>
                <p className="mt-2 text-[11px]" style={{ color: COLORS.textMuted }}>Blue = third-party; grey = standard library.</p>
              </details>
            )}
          </div>
        )}

        {tab === 'explorer' && (
          <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
            <div className="max-h-[560px] overflow-auto rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
              <RepoTree tree={overview.tree} selectedPath={selectedPath} onSelect={(n) => setSelectedPath(n.path)} />
            </div>
            {detail}
          </div>
        )}

        {tab === 'findings' && (
          <div className="space-y-5">
            <FindingsList
              findings={overview.findings} truncated={overview.findings_truncated} modules={moduleNames}
              moduleFilter={moduleFilter} onModuleFilter={setModuleFilter} onSelectFile={(p) => { setSelectedPath(p); setTab('graph') }}
            />

            {errors.length > 0 && (
              <section>
                <h2 className="mb-2 text-[15px] font-semibold" style={{ color: COLORS.danger }}>Files not analysed ({errors.length})</h2>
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
