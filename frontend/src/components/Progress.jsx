import { COLORS } from '../constants'

// Determinate bar when the backend reports a total, animated shimmer otherwise.
export default function Progress({ done = 0, total = 0, label }) {
  const determinate = total > 0
  const pct = determinate ? Math.min(100, Math.round((done / total) * 100)) : 0
  return (
    <div role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={determinate ? pct : undefined} aria-label="Analysis progress">
      <div className="mb-1.5 flex items-center justify-between gap-3 text-xs" style={{ color: COLORS.textSecondary }}>
        <span className="truncate font-mono">{label || 'Working…'}</span>
        {determinate && <span className="shrink-0 tabular-nums">{done}/{total} files</span>}
      </div>
      <div className="h-1.5 overflow-hidden rounded-full" style={{ backgroundColor: COLORS.surface2 }}>
        <div
          className={`h-full rounded-full ${determinate ? '' : 'rg-shimmer w-1/3'}`}
          style={{
            width: determinate ? `${Math.max(pct, 3)}%` : undefined,
            background: `linear-gradient(90deg, ${COLORS.accent}, ${COLORS.info}, ${COLORS.success})`,
            boxShadow: `0 0 12px ${COLORS.glowAccentStrong}`,
            transition: 'width 0.4s ease',
          }}
        />
      </div>
    </div>
  )
}
