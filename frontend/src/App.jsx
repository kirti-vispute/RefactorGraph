import { useEffect, useRef, useState } from 'react'
import { analyzeCode, getConfig, getRepoFile, getRepoJob, pollJob, startRepoGithub, startRepoZip } from './api'
import CodeInputPage from './components/CodeInputPage'
import ModeNav from './components/ModeNav'
import PRPage from './components/PRPage'
import RepoInputPage from './components/RepoInputPage'
import RepoResultsPage from './components/RepoResultsPage'
import ResultsPage from './components/ResultsPage'

export default function App() {
  const [mode, setMode] = useState('file')
  const [config, setConfig] = useState(null)

  // single file
  const [analysis, setAnalysis] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // repository
  const [repoBusy, setRepoBusy] = useState(false)
  const [repoJob, setRepoJob] = useState(null)
  const [repoError, setRepoError] = useState(null)
  const [repo, setRepo] = useState(null) // { jobId, overview }
  const [fileView, setFileView] = useState(null) // { path, analysis }
  const [openingPath, setOpeningPath] = useState(null)
  const abortRef = useRef(null)

  useEffect(() => {
    getConfig().then(setConfig).catch(() => {}) // optional: UI works without it
    return () => abortRef.current?.abort()
  }, [])

  // Switching between overview <-> file view must not keep the old scroll offset.
  useEffect(() => {
    window.scrollTo?.(0, 0)
  }, [fileView, repo, analysis])

  async function handleAnalyze(source, filename) {
    setLoading(true)
    setError(null)
    try {
      const result = await analyzeCode(source, filename)
      setAnalysis(result)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function handleReset() {
    setAnalysis(null)
    setError(null)
  }

  async function runRepo(start) {
    setRepoBusy(true)
    setRepoError(null)
    setRepoJob(null)
    const ctrl = new AbortController()
    abortRef.current = ctrl
    try {
      const { job_id: id } = await start()
      const done = await pollJob(getRepoJob, id, { signal: ctrl.signal, onProgress: setRepoJob })
      setRepo({ jobId: id, overview: done.result })
    } catch (err) {
      if (!ctrl.signal.aborted) setRepoError(err.message)
    } finally {
      setRepoBusy(false)
    }
  }

  async function openRepoFile(path) {
    setOpeningPath(path)
    try {
      setFileView({ path, analysis: await getRepoFile(repo.jobId, path) })
    } catch (err) {
      setRepoError(err.message)
    } finally {
      setOpeningPath(null)
    }
  }

  if (mode === 'file' && analysis) {
    return <ResultsPage analysis={analysis} onReset={handleReset} />
  }

  if (mode === 'repo' && repo && fileView) {
    return (
      <ResultsPage
        analysis={fileView.analysis}
        onReset={() => setFileView(null)}
        resetLabel="Back to Repository"
        crumb={repo.overview.meta.name}
      />
    )
  }

  if (mode === 'repo' && repo) {
    return (
      <>
        {repoError && (
          <p role="alert" className="mx-auto max-w-6xl px-6 pt-4 text-[13px]" style={{ color: '#C62F3B' }}>{repoError}</p>
        )}
        <RepoResultsPage
          overview={repo.overview}
          onOpenFile={openRepoFile}
          openingPath={openingPath}
          onReset={() => { setRepo(null); setRepoError(null) }}
        />
      </>
    )
  }

  return (
    <>
      <ModeNav mode={mode} onChange={setMode} />
      {mode === 'file' && <CodeInputPage onAnalyze={handleAnalyze} loading={loading} apiError={error} />}
      {mode === 'repo' && (
        <RepoInputPage
          busy={repoBusy}
          job={repoJob}
          error={repoError}
          limits={config?.limits}
          onGithub={(r, ref) => runRepo(() => startRepoGithub(r, ref))}
          onZip={(file) => runRepo(() => startRepoZip(file))}
        />
      )}
      {mode === 'pr' && <PRPage config={config} />}
    </>
  )
}
