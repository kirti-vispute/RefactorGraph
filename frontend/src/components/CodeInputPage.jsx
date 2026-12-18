import { Loader2, Upload, Wand2 } from 'lucide-react'
import { useRef, useState } from 'react'
import { COLORS, SMELL_LABELS } from '../constants'
import HeroGraph3D from './HeroGraph3D'

const SMELL_CHIP_COLOR = {
  long_method: COLORS.warning,
  feature_envy: COLORS.danger,
  god_class: '#0F6B78',
}

const PLACEHOLDER = `class OrderProcessor:
    def process(self, order):
        ...
`

// One click to a real result: a class with a Feature Envy method and a long parameter list.
const SAMPLE = `class Customer:
    def __init__(self, name, vip, region, discount, vat, fee, tax, items):
        self.name = name
        self.items = items


class Order:
    def __init__(self, a, b, c, d, e, f, g):
        self.a = a

    def total(self, customer):
        t = 0
        for i in customer.items:
            if customer.vip and i.price > 10:
                t += i.price * customer.discount
            elif customer.region == "EU":
                t += i.price * customer.vat
            else:
                t += i.price
        return t + customer.fee + customer.tax
`

const STEPS = [
  { n: '01', title: 'Parse', text: 'Your Python becomes a syntax tree, then a graph of modules, classes, methods, attributes and calls.' },
  { n: '02', title: 'Score', text: 'A graph attention network over CodeBERT embeddings flags Long Method, Feature Envy and God Class.' },
  { n: '03', title: 'Measure', text: 'Fixed rules catch Long Parameter List (over 5) and Complex Method (over 10), and cross-check every model flag.' },
  { n: '04', title: 'Recommend', text: 'Every finding names the refactoring to apply. RefactorGraph never edits your code.' },
]

// the editor card is always dark: code reads best on ink, and it anchors the page
const INK = { panel: '#16170f', bar: '#1d1e19', line: '#2c2d27', text: '#ece9df', muted: '#8d8b80' }

export default function CodeInputPage({ onAnalyze, loading, apiError }) {
  const [source, setSource] = useState('')
  const [filename, setFilename] = useState('input.py')
  const [localError, setLocalError] = useState(null)
  const fileInputRef = useRef(null)

  function handleFile(e) {
    const file = e.target.files?.[0]
    e.target.value = '' // allow re-selecting the same file later
    if (!file) return

    if (!file.name.toLowerCase().endsWith('.py')) {
      setLocalError(`"${file.name}" is not a .py file. Only Python source files are supported.`)
      return
    }

    const reader = new FileReader()
    reader.onload = () => {
      setSource(String(reader.result ?? ''))
      setFilename(file.name)
      setLocalError(null)
    }
    reader.onerror = () => setLocalError('Could not read the selected file.')
    reader.readAsText(file)
  }

  function handleSubmit(e) {
    e.preventDefault()
    if (loading) return
    if (!source.trim()) {
      setLocalError('Paste some Python code or upload a .py file first.')
      return
    }
    setLocalError(null)
    onAnalyze(source, filename.trim() || 'input.py')
  }

  function useSample() {
    setSource(SAMPLE)
    setFilename('orders.py')
    setLocalError(null)
  }

  const error = localError || apiError
  const ghost = 'inline-flex w-full items-center justify-center gap-1.5 rounded-[8px] border px-3.5 py-2 text-[13px] font-medium transition-colors hover:bg-white/5 sm:w-auto'

  return (
    <main className="animate-fade-in mx-auto w-full max-w-6xl px-5 pb-16 sm:px-8">
      <div className="pt-8 lg:grid lg:min-h-[calc(100vh-130px)] lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:items-center lg:gap-14 lg:pt-0">
        <header className="mb-8 max-w-xl lg:mb-0">
          <p className="rg-eyebrow mb-5 flex items-center gap-2">
            <span className="h-px w-6" style={{ backgroundColor: COLORS.accent }} />
            Code smells, read from structure
          </p>
          <h1 className="rg-display text-[44px] sm:text-6xl lg:text-[68px]">
            Find what to <em>refactor</em>, and how.
          </h1>
          <p className="mt-5 max-w-md text-[16px] leading-7" style={{ color: COLORS.textSecondary }}>
            Paste Python. RefactorGraph builds a graph of your code, flags the smells that hurt, and names the refactoring for each one.
          </p>
          <div className="mt-6 flex flex-wrap gap-x-5 gap-y-2">
            {Object.entries(SMELL_LABELS).map(([task, label]) => (
              <span key={task} className="inline-flex items-center gap-2 text-xs font-medium" style={{ color: COLORS.textSecondary }}>
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: SMELL_CHIP_COLOR[task] }} />
                {label}
              </span>
            ))}
          </div>
          <HeroGraph3D className="mt-4 h-[180px] w-full lg:h-[230px]" />
        </header>

        <form
          onSubmit={handleSubmit}
          className="overflow-hidden rounded-[14px]"
          style={{ backgroundColor: INK.panel, boxShadow: '0 24px 60px -24px rgba(27,28,24,0.55), 0 2px 6px rgba(27,28,24,0.12)' }}
        >
          <div className="flex items-center justify-between gap-3 border-b px-4 py-2.5 sm:px-5" style={{ borderColor: INK.line, backgroundColor: INK.bar }}>
            <label htmlFor="filename" className="sr-only">Filename</label>
            <div className="flex min-w-0 items-center gap-2 font-mono text-[12px]" style={{ color: INK.muted }}>
              <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: '#C8F169' }} />
              <input
                id="filename"
                type="text"
                value={filename}
                onChange={(e) => setFilename(e.target.value)}
                className="w-full min-w-0 bg-transparent outline-none"
                style={{ color: INK.text }}
                placeholder="input.py"
              />
            </div>
            <button type="button" onClick={useSample} className={`${ghost} !w-auto shrink-0 !px-2.5 !py-1.5 !text-[12px]`} style={{ borderColor: INK.line, color: INK.text }}>
              <Wand2 size={13} />
              Try a sample
            </button>
          </div>

          <textarea
            value={source}
            onChange={(e) => setSource(e.target.value)}
            placeholder={PLACEHOLDER}
            spellCheck={false}
            rows={10}
            className="block h-[34vh] min-h-[220px] max-h-[460px] w-full resize-y px-4 py-4 font-mono text-[13px] leading-6 outline-none placeholder:text-[#6f6d63] sm:px-5 lg:h-[46vh]"
            style={{ backgroundColor: INK.panel, color: INK.text, caretColor: '#C8F169' }}
          />

          <div className="flex flex-col gap-3 border-t px-4 py-3 sm:flex-row sm:items-center sm:px-5" style={{ borderColor: INK.line, backgroundColor: INK.bar }}>
            <button type="button" onClick={() => fileInputRef.current?.click()} className={ghost} style={{ borderColor: INK.line, color: INK.text }}>
              <Upload size={14} />
              Upload Python File
            </button>
            <input ref={fileInputRef} type="file" accept=".py" onChange={handleFile} className="hidden" />

            <button
              type="submit"
              disabled={loading}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-[8px] px-5 py-2 text-[13px] font-semibold transition-all duration-150 hover:-translate-y-px hover:brightness-105 active:translate-y-0 disabled:cursor-not-allowed disabled:opacity-60 sm:ml-auto sm:w-auto"
              style={{ backgroundColor: '#C8F169', color: '#16170f' }}
            >
              {loading ? (
                <>
                  <Loader2 size={14} className="animate-spin" />
                  Analyzing…
                </>
              ) : (
                'Analyze Code'
              )}
            </button>
          </div>

          {error && (
            <p role="alert" className="m-4 rounded-md border px-4 py-2.5 text-[13px] sm:m-5" style={{ borderColor: '#5a2a30', backgroundColor: '#2a1619', color: '#ff9a9a' }}>
              {error}
            </p>
          )}
        </form>
      </div>

      <section aria-labelledby="how" className="border-t pt-14" style={{ borderColor: COLORS.borderDefault }}>
        <h2 id="how" className="rg-display mb-8 max-w-xl text-4xl sm:text-5xl">How it reads your code</h2>
        <ol className="grid gap-px overflow-hidden rounded-[14px] border sm:grid-cols-2 lg:grid-cols-4" style={{ backgroundColor: COLORS.borderDefault, borderColor: COLORS.borderDefault }}>
          {STEPS.map((s) => (
            <li key={s.n} className="p-6" style={{ backgroundColor: COLORS.surface }}>
              <div className="font-mono text-[12px] font-medium" style={{ color: COLORS.accent }}>{s.n}</div>
              <h3 className="mt-6 text-[17px] font-semibold" style={{ color: COLORS.textPrimary }}>{s.title}</h3>
              <p className="mt-2 text-[14px] leading-6" style={{ color: COLORS.textSecondary }}>{s.text}</p>
            </li>
          ))}
        </ol>
      </section>
    </main>
  )
}
