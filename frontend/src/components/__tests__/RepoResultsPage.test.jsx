import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { MOCK_REPO_OVERVIEW } from '../../testFixtures'
import RepoResultsPage from '../RepoResultsPage'

// Cytoscape needs a real canvas; the graph itself is exercised in the browser, not jsdom.
vi.mock('../RepoGraph', () => ({
  default: ({ graph, onSelect }) => (
    <div data-testid="repo-graph">
      {graph.nodes.map((n) => <button key={n.id} type="button" onClick={() => onSelect(n.id)}>node {n.id}</button>)}
    </div>
  ),
}))

function setup(overrides = {}) {
  const props = { overview: MOCK_REPO_OVERVIEW, onOpenFile: vi.fn(), onReset: vi.fn(), openingPath: null, ...overrides }
  render(<RepoResultsPage {...props} />)
  return props
}

describe('RepoResultsPage', () => {
  it('shows repo name, summary counts and the verified-tree banner', () => {
    setup()
    expect(screen.getByText('octo/demo')).toBeInTheDocument()
    expect(screen.getByText('1,234')).toBeInTheDocument()
    expect(screen.getByText(/syntax tree verified/i)).toBeInTheDocument()
  })

  it('warns instead of claiming verification when counts disagree', () => {
    setup({ overview: { ...MOCK_REPO_OVERVIEW, integrity: { files_checked: 2, files_ok: 1, ok: false, mismatched_files: ['pkg/core.py'] } } })
    expect(screen.getByText(/syntax tree mismatch in 1 of 2 files/i)).toBeInTheDocument()
  })

  it('opens on a consolidated overview where each fact appears once', () => {
    setup()
    expect(screen.getByRole('tab', { name: /overview/i })).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByLabelText('1 high, 1 medium, 1 low')).toBeInTheDocument() // one severity summary
    expect(screen.getByText('Files affected')).toBeInTheDocument()
    expect(screen.getByText('Modules affected')).toBeInTheDocument()
    expect(screen.getByText('By type')).toBeInTheDocument()
    expect(screen.getByText('Cross-file & architectural issues')).toBeInTheDocument()
    expect(screen.getByText('2 copies of helper')).toBeInTheDocument()
    expect(screen.getByText('Hotspot files')).toBeInTheDocument()
    expect(screen.queryByText('Severity by category')).toBeNull() // redundant with "By type": removed
    expect(screen.queryByText('Modules')).toBeNull() // single module: nothing to compare
  })

  it('clicking a graph node shows that file’s analysis with line numbers, and opens the full analysis', async () => {
    const { onOpenFile } = setup()
    await userEvent.click(screen.getByRole('tab', { name: /dependency graph/i }))
    await userEvent.click(screen.getByRole('button', { name: 'node pkg/core.py' }))
    const panel = screen.getByRole('button', { name: /open full analysis/i }).closest('div[class*="overflow-hidden"]')
    expect(within(panel).getAllByText('Engine.run').length).toBeGreaterThan(0)
    expect(within(panel).getByText('pkg/core.py:4–29')).toBeInTheDocument()
    expect(within(panel).getByText(/Statements 21 >= 15/)).toBeInTheDocument()
    expect(within(panel).getByText('pkg/util.py')).toBeInTheDocument() // dependency neighbour
    await userEvent.click(screen.getByRole('button', { name: /open full analysis/i }))
    expect(onOpenFile).toHaveBeenCalledWith('pkg/core.py')
  })

  it('syntax tree tab: expands a file to reveal definitions and their smell badges', async () => {
    setup()
    await userEvent.click(screen.getByRole('tab', { name: /syntax tree/i }))
    await userEvent.click(screen.getAllByRole('button', { name: /expand definitions/i })[0])
    await userEvent.click(screen.getByRole('button', { name: 'Expand' }))
    expect(screen.getByText('run')).toBeInTheDocument()
    expect(screen.getByTitle(/model score 93\.0%/i)).toBeInTheDocument()
  })

  it('findings tab: one consolidated list, filterable by severity and category, with parse errors listed', async () => {
    setup()
    await userEvent.click(screen.getByRole('tab', { name: /^findings$/i }))
    expect(screen.getByText('3 of 3 finding(s)')).toBeInTheDocument()
    expect(screen.getByText('score 93.0%')).toBeInTheDocument()
    expect(screen.getByText(/parameters 7 > 5/)).toBeInTheDocument()
    expect(screen.getByText(/files not analysed \(1\)/i)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'high' }))
    expect(screen.getByText('1 of 3 finding(s)')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'high' }))
    await userEvent.click(screen.getByRole('button', { name: 'Duplicated logic' }))
    expect(screen.getByText('1 of 3 finding(s)')).toBeInTheDocument()
    expect(screen.getByText('2 copies of helper')).toBeInTheDocument()
    expect(screen.queryByText('Engine.run')).toBeNull()
  })

  it('clicking a module in the overview jumps to its findings', async () => {
    const mod = MOCK_REPO_OVERVIEW.report.modules[0]
    const report = { ...MOCK_REPO_OVERVIEW.report, modules: [mod, { ...mod, module: 'tests', n_findings: 0, high: 0, medium: 0, low: 0 }] }
    setup({ overview: { ...MOCK_REPO_OVERVIEW, report } })
    await userEvent.click(screen.getAllByTitle(/show this module's findings/i)[0])
    expect(screen.getByRole('tab', { name: /^findings$/i })).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByLabelText('Filter by module')).toHaveValue('pkg')
  })

  it('graph tab lists external packages', async () => {
    setup()
    await userEvent.click(screen.getByRole('tab', { name: /dependency graph/i }))
    expect(screen.getByTestId('repo-graph')).toBeInTheDocument()
    expect(screen.getByText('requests')).toBeInTheDocument()
  })

  it('reset button calls onReset', async () => {
    const { onReset } = setup()
    await userEvent.click(screen.getByRole('button', { name: /analyze another repository/i }))
    expect(onReset).toHaveBeenCalled()
  })
})
