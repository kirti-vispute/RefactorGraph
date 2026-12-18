import { COLORS } from './constants'

// Metric corroboration of a model flag (see backend/app/smell_evidence.py).
// The model's own score is never altered by this -- it is shown next to it.
export const VERDICT_META = {
  confirmed: { label: 'metrics agree', color: COLORS.success, hint: 'The measured metrics also meet the project\'s smell definition.' },
  unconfirmed: { label: 'metrics below definition', color: COLORS.warning, hint: 'The model flagged this, but the measured metrics are below the project\'s smell definition - treat as lower confidence.' },
  metrics_only: { label: 'metrics only', color: COLORS.info, hint: 'The metrics meet the smell definition although the model score is below its threshold.' },
}

// Right-hand text of a finding row, by detector.
export function findingDetail(f) {
  if (f.detector === 'model') return `score ${(f.score * 100).toFixed(1)}%`
  if (f.detector === 'metrics') return `model ${(f.score * 100).toFixed(1)}% · ${f.detail.split(': ').pop()}`
  return f.detail
}
