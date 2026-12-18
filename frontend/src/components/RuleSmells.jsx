import { Ruler } from 'lucide-react'
import { COLORS, SMELL_COLORS } from '../constants'

// Rule-based findings: a measured value against a published threshold -- NOT
// a model score, and labelled as such.
export default function RuleSmells({
  findings,
  title = 'Rule-based Smells',
  description = 'Measured directly from the syntax tree against fixed thresholds (not model predictions).',
}) {
  if (!findings || findings.length === 0) return null
  return (
    <section>
      <h2 className="mb-1 text-[15px] font-semibold" style={{ color: COLORS.textPrimary }}>{title}</h2>
      <p className="mb-3 text-xs" style={{ color: COLORS.textMuted }}>
        {description}
      </p>
      <ul className="divide-y overflow-hidden rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
        {findings.map((f) => (
          <li key={`${f.smell}:${f.name}:${f.line_start}`} className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-[13px]" style={{ borderColor: COLORS.divider }}>
            <span className="flex min-w-0 items-center gap-2">
              <Ruler size={13} style={{ color: SMELL_COLORS[f.smell] }} />
              <span className="shrink-0 rounded-[4px] px-1.5 py-0.5 text-[10px] font-semibold uppercase" style={{ backgroundColor: COLORS.elevated, color: SMELL_COLORS[f.smell] }}>
                {f.label}
              </span>
              <span className="truncate font-mono" style={{ color: COLORS.textPrimary }}>{f.name}</span>
              <span className="shrink-0 text-xs" style={{ color: COLORS.textMuted }}>L{f.line_start}–{f.line_end}</span>
            </span>
            <span className="flex items-center gap-3 text-xs" style={{ color: COLORS.textSecondary }}>
              <span className="tabular-nums">{f.explanation}</span>
              <span className="rounded-full border px-2 py-0.5" style={{ borderColor: COLORS.borderStrong }}>{f.refactoring}</span>
            </span>
          </li>
        ))}
      </ul>
    </section>
  )
}
