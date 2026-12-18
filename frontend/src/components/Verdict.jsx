import { COLORS } from '../constants'
import { VERDICT_META } from '../verdict'

export function VerdictBadge({ verdict }) {
  const meta = VERDICT_META[verdict]
  if (!meta) return null
  return (
    <span
      className="shrink-0 rounded-full border px-1.5 py-0.5 text-[10px] font-medium"
      style={{ borderColor: `${meta.color}66`, color: meta.color }}
      title={meta.hint}
    >
      {meta.label}
    </span>
  )
}

// One line per measured check: "Statements 21 >= 15".
export function EvidenceList({ evidence }) {
  if (!evidence || evidence.length === 0) return null
  return (
    <ul className="space-y-1 font-mono text-[12px]">
      {evidence.map((c) => (
        <li key={c.label} className="flex items-center gap-2" style={{ color: c.met ? COLORS.textPrimary : COLORS.textMuted }}>
          <span aria-hidden>{c.met ? '✓' : '✗'}</span>
          <span>{c.label}: {c.value} {c.op} {c.threshold}</span>
        </li>
      ))}
    </ul>
  )
}
