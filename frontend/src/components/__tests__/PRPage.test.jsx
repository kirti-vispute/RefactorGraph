import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { askAssistant, assistPR, getPRJob, startPRAnalysis } from '../../api'
import PRPage from '../PRPage'

vi.mock('../../api', async () => {
  const actual = await vi.importActual('../../api')
  return { ...actual, startPRAnalysis: vi.fn(), getPRJob: vi.fn(), assistPR: vi.fn(), askAssistant: vi.fn() }
})

const DONE_JOB = {
  id: 'job1', status: 'done', progress: { done: 1, total: 1, current: '' },
  result: {
    markdown: '<!-- refactorgraph-pr-report -->\n### RefactorGraph - code smells in this PR',
    comment: null,
    preflight: [
      { severity: 'error', category: 'merge', title: 'Merge conflicts with the base branch', detail: 'feat conflicts with main', suggestion: 'git merge origin/main', file: null, line: null },
    ],
    report: {
      pr: { owner: 'o', repo: 'r', number: 7, title: 'Add feature', url: 'https://github.com/o/r/pull/7', state: 'open', draft: false, head_ref: 'feat', base_ref: 'main', mergeable_state: 'dirty' },
      summary: { n_py_analyzed: 2, introduced: 1, touched: 0, existing: 1 },
      files: [{ path: 'a.py', parse_error: false, flagged: [
        { file: 'a.py', category: 'introduced', smell: 'god_class', label: 'God Class', name: 'Big', line_start: 3, detector: 'model', score: 0.9, detail: 'methods=30', refactoring: 'Split Class' },
        { file: 'a.py', category: 'existing', smell: 'long_method', label: 'Long Method', name: 'old_fn', line_start: 90, detector: 'model', score: 0.8, detail: 'loc=80', refactoring: 'Extract Method' },
      ] }],
    },
  },
}

beforeEach(() => {
  vi.resetAllMocks()
})

describe('PRPage', () => {
  it('validates input before calling the API', async () => {
    render(<PRPage config={{ ai_assistant: true }} />)
    await userEvent.click(screen.getByRole('button', { name: /analyze pr/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/pull request url/i)
    expect(startPRAnalysis).not.toHaveBeenCalled()
  })

  it('shows introduced smells, hides pre-existing ones by default, and surfaces pre-merge problems', async () => {
    startPRAnalysis.mockResolvedValue({ job_id: 'job1' })
    getPRJob.mockResolvedValue(DONE_JOB)
    render(<PRPage config={{ ai_assistant: true }} />)
    await userEvent.type(screen.getByLabelText(/^pull request$/i), 'o/r#7')
    await userEvent.click(screen.getByRole('button', { name: /analyze pr/i }))

    expect(await screen.findByText('Big')).toBeInTheDocument()
    expect(screen.getByText('new in this PR')).toBeInTheDocument()
    expect(screen.queryByText('old_fn')).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /show 1 pre-existing/i }))
    expect(screen.getByText('old_fn')).toBeInTheDocument()
    expect(screen.getByText('Merge conflicts with the base branch')).toBeInTheDocument()
    expect(startPRAnalysis).toHaveBeenCalledWith('o/r#7', false)
  })

  it('shows the API error when analysis fails', async () => {
    startPRAnalysis.mockRejectedValue(new Error('GitHub could not find that pull request'))
    render(<PRPage config={null} />)
    await userEvent.type(screen.getByLabelText(/^pull request$/i), 'o/r#7')
    await userEvent.click(screen.getByRole('button', { name: /analyze pr/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/could not find/i)
  })

  it('assistant answers a question about the loaded PR', async () => {
    startPRAnalysis.mockResolvedValue({ job_id: 'job1' })
    getPRJob.mockResolvedValue(DONE_JOB)
    assistPR.mockResolvedValue({ enabled: true, answer: 'Rebase onto main.', steps: [{ tool: 'get_ci_failures', input: {} }] })
    render(<PRPage config={{ ai_assistant: true }} />)
    await userEvent.type(screen.getByLabelText(/^pull request$/i), 'o/r#7')
    await userEvent.click(screen.getByRole('button', { name: /analyze pr/i }))
    await screen.findByText('Big')

    await userEvent.type(screen.getByLabelText(/question for the assistant/i), 'why blocked?')
    await userEvent.click(screen.getByRole('button', { name: /ask assistant/i }))
    expect(await screen.findByText('Rebase onto main.')).toBeInTheDocument()
    expect(assistPR).toHaveBeenCalledWith('job1', 'why blocked?', '')
  })

  it('standalone assistant works without a PR and is disabled when the server has no AI key', async () => {
    askAssistant.mockResolvedValue({ enabled: true, answer: 'Resolve the conflict markers.', steps: [] })
    const { unmount } = render(<PRPage config={{ ai_assistant: true }} />)
    await userEvent.type(screen.getByLabelText(/error or ci log/i), 'CONFLICT (content)')
    await userEvent.click(screen.getByRole('button', { name: /ask assistant/i }))
    await waitFor(() => expect(askAssistant).toHaveBeenCalledWith('', 'CONFLICT (content)'))
    expect(await screen.findByText(/resolve the conflict markers/i)).toBeInTheDocument()
    unmount()

    render(<PRPage config={{ ai_assistant: false }} />)
    expect(screen.getByRole('button', { name: /ask assistant/i })).toBeDisabled()
    expect(screen.getByText(/ai assistant is off/i)).toBeInTheDocument()
  })
})
