import { ArrowDownLeft, ArrowUpRight, RefreshCcw } from 'lucide-react'
import { COLORS, EDGE_KIND_COLORS, ROLE_LABELS, SEVERITY_ORDER } from '../constants'
import Button from './Button'
import FindingCard from './FindingCard'
import { SeverityBar } from './Severity'

function Neighbours({ title, icon: Icon, edges, field, onSelect }) {
  if (edges.length === 0) return null
  return (
    <div>
      <h4 className="mb-1 flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wide" style={{ color: COLORS.textMuted }}><Icon size={12} />{title} ({edges.length})</h4>
      <ul className="space-y-0.5">
        {edges.slice(0, 12).map((e) => (
          <li key={e[field]} className="flex items-baseline justify-between gap-2 text-[12px]">
            <button type="button" onClick={() => onSelect(e[field])} className="truncate text-left font-mono hover:underline" style={{ color: COLORS.info }}>{e[field]}</button>
            <span className="shrink-0 text-[10px]" style={{ color: EDGE_KIND_COLORS[e.kinds.includes('call') ? 'call' : e.kinds[0]] }}>
              {e.kinds.join('+')}{e.calls ? ` ×${e.calls}` : ''}{e.weak ? ' (weak)' : ''}
            </span>
          </li>
        ))}
        {edges.length > 12 && <li className="text-[11px]" style={{ color: COLORS.textMuted }}>…and {edges.length - 12} more</li>}
      </ul>
    </div>
  )
}

/** Drill-down for one file: its metrics, every finding that touches it (with line
 * numbers), and what it depends on / what depends on it. */
export default function FileDetail({ file, node, findings, edges, onOpen, onSelect, opening }) {
  if (!file) {
    return (
      <div className="flex min-h-[140px] items-center justify-center rounded-[10px] border px-4 text-center text-[13px]" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface, color: COLORS.textMuted }}>
        Select a file to see its analysis.
      </div>
    )
  }
  const ok = file.status === 'ok'
  const mine = findings.filter((f) => f.files.includes(file.path))
  const sev = Object.fromEntries(SEVERITY_ORDER.map((s) => [s, mine.filter((f) => f.severity === s).length]))
  const outE = edges.filter((e) => e.source === file.path)
  const inE = edges.filter((e) => e.target === file.path)
  return (
    <div className="overflow-hidden rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
      <div className="space-y-3 p-4">
        <div className="break-all font-mono text-[13px] font-semibold" style={{ color: COLORS.textPrimary }}>{file.path}</div>
        {ok ? (
          <>
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs" style={{ color: COLORS.textSecondary }}>
              <span>{file.loc} lines</span><span>{file.n_classes} classes</span><span>{file.n_methods} methods</span><span>{file.n_functions} functions</span>
            </div>
            {node && (
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                <span className="rounded-full border px-2 py-0.5" style={{ borderColor: COLORS.borderDefault, color: COLORS.textSecondary }}>module {node.module}</span>
                <span className="rounded-full border px-2 py-0.5" style={{ borderColor: COLORS.borderDefault, color: COLORS.textSecondary }}>fan-in {node.fan_in}</span>
                <span className="rounded-full border px-2 py-0.5" style={{ borderColor: COLORS.borderDefault, color: COLORS.textSecondary }}>fan-out {node.fan_out}</span>
                {node.instability != null && <span className="rounded-full border px-2 py-0.5" style={{ borderColor: COLORS.borderDefault, color: COLORS.textSecondary }} title="fan-out / (fan-in + fan-out)">instability {node.instability}</span>}
                {node.in_cycle && <span className="flex items-center gap-1 rounded-full border px-2 py-0.5" style={{ borderColor: `${COLORS.danger}66`, color: COLORS.danger }}><RefreshCcw size={10} />import cycle</span>}
                {node.roles.map((r) => <span key={r} className="rounded-full border px-2 py-0.5" style={{ borderColor: `${COLORS.accent}66`, color: COLORS.accentHover }}>{ROLE_LABELS[r] || r}</span>)}
              </div>
            )}
            {mine.length > 0 && (
              <div>
                <div className="mb-1 text-[11px]" style={{ color: COLORS.textMuted }}>{mine.length} finding(s): {sev.high} high · {sev.medium} medium · {sev.low} low</div>
                <SeverityBar counts={sev} />
              </div>
            )}
            <Button variant="primary" className="w-full font-semibold" disabled={opening} onClick={() => onOpen(file.path)}>
              {opening ? 'Opening…' : 'Open full analysis & graph'}
            </Button>
          </>
        ) : (
          <p className="text-xs" style={{ color: COLORS.danger }}>{file.status === 'parse_error' ? 'Parse error: ' : ''}{file.error}</p>
        )}
      </div>

      {ok && mine.length > 0 && (
        <ul className="max-h-[360px] divide-y overflow-auto border-t" style={{ borderColor: COLORS.divider }}>
          {mine.map((f) => <FindingCard key={f.id} f={f} onSelectFile={onSelect} focusFile={file.path} />)}
        </ul>
      )}
      {ok && mine.length === 0 && <p className="border-t px-4 py-3 text-xs" style={{ borderColor: COLORS.divider, color: COLORS.success }}>No findings in this file.</p>}

      {ok && (outE.length > 0 || inE.length > 0) && (
        <div className="space-y-3 border-t p-4" style={{ borderColor: COLORS.divider }}>
          <Neighbours title="Depends on" icon={ArrowUpRight} edges={outE} field="target" onSelect={onSelect} />
          <Neighbours title="Used by" icon={ArrowDownLeft} edges={inE} field="source" onSelect={onSelect} />
        </div>
      )}
    </div>
  )
}
