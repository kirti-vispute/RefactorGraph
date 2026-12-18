import { COLORS, SMELL_COLORS } from '../constants'
import { VerdictBadge } from './Verdict'
import { SeverityBadge } from './Severity'

const KIND_COLOR = { duplicated_logic: '#E58AE0', circular_dependency: '#FF8FA3', excessive_coupling: '#F2994A', hub_like_dependency: '#B48CFF' }
const MEASURED = new Set(['model', 'rule', 'metrics'])

// One finding: header, then either the measured evidence (smells) or the
// explanation (duplication / architecture), then where it is.
export default function FindingCard({ f, onSelectFile, focusFile }) {
  const color = SMELL_COLORS[f.kind] || KIND_COLOR[f.kind] || COLORS.accent
  const locs = focusFile ? [...f.locations].sort((a, b) => (b.file === focusFile) - (a.file === focusFile)) : f.locations
  const measured = MEASURED.has(f.detector) && f.evidence?.length > 0
  return (
    <li className="px-4 py-3 text-[13px]" style={{ borderColor: COLORS.divider }}>
      <div className="flex flex-wrap items-center gap-2">
        <SeverityBadge severity={f.severity} />
        <span className="rounded-[4px] px-1.5 py-0.5 text-[10px] font-semibold uppercase" style={{ backgroundColor: COLORS.elevated, color }}>{f.label}</span>
        <span className="truncate font-mono" style={{ color: COLORS.textPrimary }}>{f.title}</span>
        <VerdictBadge verdict={f.verdict} />
        {f.detector === 'model' && f.score != null && <span className="font-mono text-xs tabular-nums" style={{ color: COLORS.textMuted }} title="Raw model output, not a calibrated probability">score {(f.score * 100).toFixed(1)}%</span>}
      </div>
      {measured ? (
        <p className="mt-1 font-mono text-[11px]" style={{ color: COLORS.textSecondary }}>
          {f.evidence.map((c) => `${c.label} ${c.value} ${c.op} ${c.threshold}`).join('  ·  ')}
        </p>
      ) : (
        <p className="mt-1 text-xs leading-relaxed" style={{ color: COLORS.textSecondary }}>{f.explanation}</p>
      )}
      <ul className="mt-1.5 flex flex-wrap gap-x-4 gap-y-0.5">
        {locs.slice(0, 6).map((l) => (
          <li key={`${l.file}:${l.line_start}:${l.name}`}>
            <button type="button" onClick={() => onSelectFile?.(l.file)} className="font-mono text-[11px] underline-offset-2 hover:underline" style={{ color: l.file === focusFile ? COLORS.accentHover : COLORS.info }}>
              {l.file}{l.line_start != null ? `:${l.line_start}${l.line_end && l.line_end !== l.line_start ? `–${l.line_end}` : ''}` : ''}
            </button>
          </li>
        ))}
        {locs.length > 6 && <li className="text-[11px]" style={{ color: COLORS.textMuted }}>+{locs.length - 6} more</li>}
        <li className="ml-auto text-[11px]" style={{ color: COLORS.textMuted }}>→ <span style={{ color: COLORS.accentHover }}>{f.refactoring}</span></li>
      </ul>
    </li>
  )
}
