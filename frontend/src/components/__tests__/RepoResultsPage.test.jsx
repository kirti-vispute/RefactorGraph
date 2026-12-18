import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { MOCK_REPO_OVERVIEW } from '../../testFixtures'
import RepoResultsPage from '../RepoResultsPage'

// Cytoscape needs a real canvas; the dependency graph is exercised in the browser, not jsdom.
vi.mock('../ImportGraph', () => ({ default: () => <div data-testid="import-graph" /> }))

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
    expect(screen.getByText(/syntax tree verified for 2 files/i)).toBeInTheDocument()
  })

  it('warns instead of claiming verification when counts disagree', () => {
    setup({ overview: { ...MOCK_REPO_OVERVIEW, integrity: { files_checked: 2, files_ok: 1, ok: false, mismatched_files: ['pkg/core.py'] } } })
    expect(screen.getByText(/syntax tree mismatch in 1 of 2 files/i)).toBeInTheDocument()
  })

  it('selecting a file shows its details and opens the full analysis', async () => {
    const { onOpenFile } = setup()
    await userEvent.click(screen.getByText('core.py'))
    expect(screen.getByText('pkg/core.py')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /open full analysis/i }))
    expect(onOpenFile).toHaveBeenCalledWith('pkg/core.py')
  })

  it('expands a file to reveal classes, methods and their smell badges', async () => {
    setup()
    await userEvent.click(screen.getAllByRole('button', { name: /expand definitions/i })[0])
    await userEvent.click(screen.getByRole('button', { name: 'Expand' }))
    expect(screen.getByText('run')).toBeInTheDocument()
    expect(screen.getByTitle(/model score 93\.0%/i)).toBeInTheDocument()
  })

  it('findings tab distinguishes model scores from rule measurements and lists parse errors', async () => {
    setup()
    await userEvent.click(screen.getByRole('tab', { name: /findings/i }))
    expect(screen.getByText('score 93.0%')).toBeInTheDocument()
    expect(screen.getByText('7 parameters (limit 5)')).toBeInTheDocument()
    expect(screen.getByText(/could not be analysed \(1\)/i)).toBeInTheDocument()
    expect(screen.getByText(/not a calibrated probability/i)).toBeInTheDocument()
  })

  it('dependencies tab lists external packages', async () => {
    setup()
    await userEvent.click(screen.getByRole('tab', { name: /dependencies/i }))
    expect(screen.getByTestId('import-graph')).toBeInTheDocument()
    expect(screen.getByText('requests')).toBeInTheDocument()
  })

  it('reset button calls onReset', async () => {
    const { onReset } = setup()
    await userEvent.click(screen.getByRole('button', { name: /analyze another repository/i }))
    expect(onReset).toHaveBeenCalled()
  })
})
