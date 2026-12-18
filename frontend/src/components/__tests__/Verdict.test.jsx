import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { findingDetail } from '../../verdict'
import { EvidenceList, VerdictBadge } from '../Verdict'

describe('metric verdicts', () => {
  it('labels each verdict and hides unknown ones', () => {
    const { rerender } = render(<VerdictBadge verdict="confirmed" />)
    expect(screen.getByText('metrics agree')).toBeInTheDocument()
    rerender(<VerdictBadge verdict="unconfirmed" />)
    expect(screen.getByText('metrics below definition')).toBeInTheDocument()
    rerender(<VerdictBadge verdict="metrics_only" />)
    expect(screen.getByText('metrics only')).toBeInTheDocument()
    rerender(<VerdictBadge verdict={null} />)
    expect(screen.queryByText(/metrics/)).toBeNull()
  })

  it('lists measured value against threshold', () => {
    render(<EvidenceList evidence={[{ label: 'Statements', value: 21, op: '>=', threshold: 15, met: true }, { label: 'Own accesses', value: 4, op: '<', threshold: 3, met: false }]} />)
    expect(screen.getByText('Statements: 21 >= 15')).toBeInTheDocument()
    expect(screen.getByText('Own accesses: 4 < 3')).toBeInTheDocument()
  })

  it('formats the right-hand text by detector', () => {
    expect(findingDetail({ detector: 'model', score: 0.912 })).toBe('score 91.2%')
    expect(findingDetail({ detector: 'rule', detail: 'Parameters 7 > 5' })).toBe('Parameters 7 > 5')
    expect(findingDetail({ detector: 'metrics', score: 0.2, detail: 'Meets the definition: Statements 30 >= 15' })).toBe('model 20.0% · Statements 30 >= 15')
  })
})
