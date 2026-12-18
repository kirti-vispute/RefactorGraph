import { COLORS, SEVERITY_COLORS, SEVERITY_ORDER } from '../constants'

export function SeverityBadge({ severity }) {
  if (!severity) return null
  const c = SEVERITY_COLORS[severity]
  return (
    <span className="shrink-0 rounded-[4px] px-1.5 py-0.5 text-[10px] font-bold uppercase" style={{ backgroundColor: `${c}24`, color: c }} title="Severity is a heuristic - see the report footnote">
      {severity}
    </span>
  )
}

// Stacked bar for {high, medium, low} counts.
export function SeverityBar({ counts, height = 8 }) {
  const total = SEVERITY_ORDER.reduce((n, s) => n + (counts?.[s] || 0), 0)
  if (!total) return <div className="rounded-full" style={{ height, backgroundColor: COLORS.elevated }} />
  return (
    <div className="flex overflow-hidden rounded-full" style={{ height, backgroundColor: COLORS.elevated }} role="img" aria-label={SEVERITY_ORDER.map((s) => `${counts[s] || 0} ${s}`).join(', ')}>
      {SEVERITY_ORDER.map((s) => (counts[s] ? <div key={s} style={{ width: `${(counts[s] / total) * 100}%`, backgroundColor: SEVERITY_COLORS[s] }} /> : null))}
    </div>
  )
}
