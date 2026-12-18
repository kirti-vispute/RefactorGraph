import { CheckCircle2, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import { CATEGORY_LABELS, COLORS, SEVERITY_COLORS, SEVERITY_ORDER } from '../constants'
import FindingCard from './FindingCard'

const PAGE = 60

function Chip({ active, color, onClick, children }) {
  return (
    <button
      type="button" onClick={onClick} aria-pressed={active}
      className="rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors"
      style={{ borderColor: active ? color : COLORS.borderDefault, color: active ? color : COLORS.textMuted, backgroundColor: active ? `${color}1a` : 'transparent' }}
    >
      {children}
    </button>
  )
}

/** Consolidated, filterable list of every finding in the repository. */
export default function FindingsList({ findings, truncated, modules, moduleFilter, onModuleFilter, onSelectFile }) {
  const [sev, setSev] = useState(null)
  const [cat, setCat] = useState(null)
  const [q, setQ] = useState('')
  const [shown, setShown] = useState(PAGE)

  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase()
    return findings.filter((f) => (!sev || f.severity === sev) && (!cat || f.category === cat) && (!moduleFilter || f.modules.includes(moduleFilter))
      && (!needle || `${f.label} ${f.title} ${f.explanation} ${f.files.join(' ')}`.toLowerCase().includes(needle)))
  }, [findings, sev, cat, moduleFilter, q])

  const sel = 'rounded-md border px-2 py-1 text-xs outline-none'
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {SEVERITY_ORDER.map((s) => <Chip key={s} active={sev === s} color={SEVERITY_COLORS[s]} onClick={() => { setSev(sev === s ? null : s); setShown(PAGE) }}>{s}</Chip>)}
        <span className="mx-1 h-4 w-px" style={{ backgroundColor: COLORS.borderDefault }} />
        {Object.entries(CATEGORY_LABELS).map(([id, label]) => <Chip key={id} active={cat === id} color={COLORS.accent} onClick={() => { setCat(cat === id ? null : id); setShown(PAGE) }}>{label}</Chip>)}
        <select value={moduleFilter} onChange={(e) => { onModuleFilter(e.target.value); setShown(PAGE) }} aria-label="Filter by module" className={`${sel} max-w-[180px]`} style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface2, color: COLORS.textPrimary }}>
          <option value="">All modules</option>
          {modules.map((m) => <option key={m} value={m}>{m}</option>)}
        </select>
        <label className="relative ml-auto">
          <Search size={12} className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2" style={{ color: COLORS.textMuted }} />
          <input value={q} onChange={(e) => { setQ(e.target.value); setShown(PAGE) }} placeholder="Search findings…" aria-label="Search findings" className={`${sel} w-44 pl-6`} style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface2, color: COLORS.textPrimary }} />
        </label>
      </div>
      <p className="text-xs" style={{ color: COLORS.textMuted }}>
        {filtered.length} of {findings.length} finding(s){truncated ? ' (list capped by the server; counts in the Overview are complete)' : ''}
      </p>
      <ul className="divide-y overflow-hidden rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
        {filtered.length === 0 && (
          <li className="flex items-center gap-2 px-4 py-4 text-[13px]" style={{ color: COLORS.success }}><CheckCircle2 size={15} />Nothing matches these filters.</li>
        )}
        {filtered.slice(0, shown).map((f) => <FindingCard key={f.id} f={f} onSelectFile={onSelectFile} />)}
      </ul>
      {filtered.length > shown && (
        <button type="button" onClick={() => setShown((n) => n + PAGE)} className="w-full rounded-md border py-2 text-xs" style={{ borderColor: COLORS.borderDefault, color: COLORS.textSecondary }}>
          Show {Math.min(PAGE, filtered.length - shown)} more
        </button>
      )}
      <p className="text-[11px]" style={{ color: COLORS.textMuted }}>
        Model Score is the model&apos;s raw output, not a calibrated probability or an accuracy. Rule, metric, clone and graph findings show measured values. Severity is a heuristic, not measured risk.
      </p>
    </section>
  )
}
