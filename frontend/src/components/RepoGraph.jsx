import cytoscape from 'cytoscape'
import dagre from 'cytoscape-dagre'
import { Maximize2, Minus, Plus, RotateCcw, Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { COLORS, EDGE_KIND_COLORS, EDGE_KIND_LABELS, SEVERITY_COLORS } from '../constants'

cytoscape.use(dagre)

const PALETTE = ['#7C8CFF', '#3DDC97', '#F2C94C', '#FF8FA3', '#5BA7FF', '#B48CFF', '#45C2B8', '#F2994A', '#9BD16B', '#E58AE0']
const COLOR_MODES = [
  { id: 'severity', label: 'Worst finding' },
  { id: 'module', label: 'Module' },
  { id: 'role', label: 'Role' },
]
const FOCUS = [
  { id: 'all', label: 'All files' },
  { id: 'findings', label: 'With findings' },
  { id: 'cycles', label: 'In cycles' },
  { id: 'hubs', label: 'Hubs & hotspots' },
]
const ROLE_COLOR = { hub: '#FF8FA3', entry: '#3DDC97', leaf: '#5BA7FF', isolated: '#707987', none: '#7C8CFF' }

function primaryKind(e) {
  return e.kinds.includes('inherit') ? 'inherit' : e.kinds.includes('call') ? 'call' : 'import'
}

function ToolButton({ label, icon: Icon, onClick }) {
  return (
    <button type="button" onClick={onClick} aria-label={label} title={label} className="rounded-md border p-1.5 transition-colors hover:bg-[#282E39]" style={{ borderColor: COLORS.borderDefault, color: COLORS.textSecondary }}>
      <Icon size={13} />
    </button>
  )
}

function nodeRole(n) {
  return n.roles.includes('hub') ? 'hub' : n.roles[0] || 'none'
}

/**
 * ONE graph for the whole repository. Node = file, edge = real import /
 * call / inheritance relation (aggregated per file pair). Filtering hides
 * elements and re-lays-out what is left; nothing is recomputed client-side.
 */
export default function RepoGraph({ graph, selectedPath, onSelect }) {
  const ref = useRef(null)
  const cyRef = useRef(null)
  const onSelectRef = useRef(onSelect)
  useEffect(() => { onSelectRef.current = onSelect }, [onSelect])

  const modules = useMemo(() => [...new Set(graph.nodes.map((n) => n.module))].sort(), [graph.nodes])
  const moduleColor = useMemo(() => Object.fromEntries(modules.map((m, i) => [m, PALETTE[i % PALETTE.length]])), [modules])

  const [kinds, setKinds] = useState({ import: true, call: true, inherit: true })
  const [colorBy, setColorBy] = useState('severity')
  const [focus, setFocus] = useState('all')
  const [moduleFilter, setModuleFilter] = useState('')
  const [hideTests, setHideTests] = useState(false)
  const [hideIsolated, setHideIsolated] = useState(false)
  const [layout, setLayout] = useState('force')
  const [query, setQuery] = useState('')
  const [hover, setHover] = useState(null)

  // build once per graph
  useEffect(() => {
    if (!ref.current || graph.nodes.length === 0) return undefined
    const cy = cytoscape({
      container: ref.current,
      elements: [
        ...graph.nodes.map((n) => ({ data: { id: n.id, label: n.label, deg: n.fan_in + n.fan_out, raw: n } })),
        ...graph.edges.map((e) => ({ data: { id: `${e.source}->${e.target}`, source: e.source, target: e.target, kind: primaryKind(e), weak: e.weak ? 1 : 0, w: Math.min(1 + Math.log2(1 + e.weight), 6), raw: e } })),
      ],
      minZoom: 0.1, maxZoom: 4, wheelSensitivity: 0.35,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(color)', width: 'mapData(deg, 0, 30, 14, 46)', height: 'mapData(deg, 0, 30, 14, 46)', label: 'data(label)', color: COLORS.textPrimary,
            'font-family': 'var(--font-mono)', 'font-size': 9, 'text-valign': 'bottom', 'text-margin-y': 3, 'text-outline-width': 2, 'text-outline-color': COLORS.bg,
            'border-width': 1.5, 'border-color': COLORS.bg, 'min-zoomed-font-size': 7,
          },
        },
        { selector: 'node[?hub]', style: { shape: 'diamond' } },
        { selector: 'node[?cyc]', style: { 'border-color': '#FF6B6B', 'border-width': 3, 'border-style': 'double' } },
        { selector: 'edge', style: { width: 'data(w)', 'line-color': 'data(color)', 'target-arrow-color': 'data(color)', 'target-arrow-shape': 'triangle', 'curve-style': 'bezier', opacity: 0.65, 'arrow-scale': 0.8 } },
        { selector: 'edge[?weak]', style: { 'line-style': 'dashed', opacity: 0.4 } },
        { selector: '.hidden', style: { display: 'none' } },
        { selector: '.dim', style: { opacity: 0.12 } },
        { selector: 'node:selected', style: { 'border-color': COLORS.accentHover, 'border-width': 4, 'border-style': 'solid' } },
        { selector: '.match', style: { 'border-color': '#FFFFFF', 'border-width': 3 } },
      ],
    })
    cy.on('tap', 'node', (evt) => onSelectRef.current?.(evt.target.id()))
    cy.on('tap', (evt) => { if (evt.target === cy) onSelectRef.current?.(null) })
    cy.on('mouseover', 'node', (evt) => setHover({ type: 'node', n: evt.target.data('raw') }))
    cy.on('mouseover', 'edge', (evt) => setHover({ type: 'edge', e: evt.target.data('raw') }))
    cy.on('mouseout', 'node, edge', () => setHover(null))
    cyRef.current = cy
    return () => { cy.destroy(); cyRef.current = null }
  }, [graph])

  // apply filters + colours, then lay out what is visible
  useEffect(() => {
    const cy = cyRef.current
    if (!cy) return
    cy.batch(() => {
      cy.nodes().forEach((node) => {
        const n = node.data('raw')
        let color = ROLE_COLOR[nodeRole(n)] || ROLE_COLOR.none
        if (colorBy === 'severity') color = n.max_severity ? SEVERITY_COLORS[n.max_severity] : COLORS.accent
        else if (colorBy === 'module') color = moduleColor[n.module]
        node.data({ color, hub: n.roles.includes('hub'), cyc: n.in_cycle })
        const hide = (hideTests && n.is_test) || (hideIsolated && n.roles.includes('isolated')) || (moduleFilter && n.module !== moduleFilter)
          || (focus === 'findings' && !n.n_findings) || (focus === 'cycles' && !n.in_cycle)
          || (focus === 'hubs' && !(n.roles.includes('hub') || n.hotspot_score >= 10))
        node.toggleClass('hidden', Boolean(hide))
      })
      cy.edges().forEach((edge) => {
        const e = edge.data('raw')
        const show = e.kinds.some((k) => kinds[k]) && !cy.getElementById(e.source).hasClass('hidden') && !cy.getElementById(e.target).hasClass('hidden')
        edge.data('color', EDGE_KIND_COLORS[edge.data('kind')])
        edge.toggleClass('hidden', !show)
      })
    })
    const visible = cy.elements().not('.hidden')
    if (visible.nodes().length === 0) return
    const opts = layout === 'layered'
      ? { name: 'dagre', rankDir: 'LR', nodeSep: 16, rankSep: 90, animate: false, fit: true, padding: 24 }
      : { name: 'cose', animate: false, fit: true, padding: 24, nodeRepulsion: () => 22000, idealEdgeLength: () => 110, nodeOverlap: 24, numIter: 1500, gravity: 0.6 }
    visible.layout(opts).run()
  }, [graph, kinds, colorBy, focus, moduleFilter, hideTests, hideIsolated, layout, moduleColor])

  // selection + search highlighting
  useEffect(() => {
    const cy = cyRef.current
    if (!cy) return
    cy.batch(() => {
      cy.elements().removeClass('dim match')
      cy.nodes().unselect()
      const q = query.trim().toLowerCase()
      if (q) {
        const hits = cy.nodes().filter((n) => n.id().toLowerCase().includes(q) && !n.hasClass('hidden'))
        cy.elements().addClass('dim')
        hits.removeClass('dim').addClass('match')
      }
      if (selectedPath) {
        const node = cy.getElementById(selectedPath)
        if (node.nonempty()) {
          node.select()
          if (!q) {
            const hood = node.closedNeighborhood()
            cy.elements().not(hood).addClass('dim')
          }
        }
      }
    })
  }, [selectedPath, query, graph, kinds, focus, moduleFilter, hideTests, hideIsolated, layout, colorBy])

  const zoom = (f) => { const cy = cyRef.current; if (cy) cy.zoom({ level: cy.zoom() * f, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }) }
  const fit = () => cyRef.current?.fit(cyRef.current.elements().not('.hidden'), 24)
  const reset = () => {
    setKinds({ import: true, call: true, inherit: true }); setColorBy('severity'); setFocus('all'); setModuleFilter('')
    setHideTests(false); setHideIsolated(false); setLayout('force'); setQuery(''); onSelect?.(null)
  }

  if (graph.nodes.length === 0) {
    return (
      <div className="flex h-48 items-center justify-center rounded-[10px] border text-[13px]" style={{ borderColor: COLORS.borderDefault, color: COLORS.textMuted, backgroundColor: COLORS.surface }}>
        No analysed files to graph.
      </div>
    )
  }

  const sel = 'rounded-md border px-2 py-1 text-xs outline-none'
  const selStyle = { borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface2, color: COLORS.textPrimary }
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-xs" style={{ color: COLORS.textSecondary }}>
        <label className="relative">
          <Search size={12} className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2" style={{ color: COLORS.textMuted }} />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find file…" aria-label="Find file in graph" className={`${sel} w-36 pl-6`} style={selStyle} />
        </label>
        <label className="flex items-center gap-1">Colour
          <select value={colorBy} onChange={(e) => setColorBy(e.target.value)} className={sel} style={selStyle} aria-label="Colour nodes by">
            {COLOR_MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-1">Show
          <select value={focus} onChange={(e) => setFocus(e.target.value)} className={sel} style={selStyle} aria-label="Focus">
            {FOCUS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-1">Module
          <select value={moduleFilter} onChange={(e) => setModuleFilter(e.target.value)} className={`${sel} max-w-[160px]`} style={selStyle} aria-label="Module filter">
            <option value="">All</option>
            {modules.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        </label>
        <span className="flex items-center gap-2">
          {Object.keys(EDGE_KIND_LABELS).map((k) => (
            <label key={k} className="flex items-center gap-1">
              <input type="checkbox" checked={kinds[k]} onChange={() => setKinds((s) => ({ ...s, [k]: !s[k] }))} aria-label={`Show ${EDGE_KIND_LABELS[k]} edges`} />
              <span style={{ color: EDGE_KIND_COLORS[k] }}>{EDGE_KIND_LABELS[k]}</span>
            </label>
          ))}
        </span>
        <label className="flex items-center gap-1"><input type="checkbox" checked={hideTests} onChange={() => setHideTests((v) => !v)} />hide tests</label>
        <label className="flex items-center gap-1"><input type="checkbox" checked={hideIsolated} onChange={() => setHideIsolated((v) => !v)} />hide isolated</label>
        <label className="flex items-center gap-1">Layout
          <select value={layout} onChange={(e) => setLayout(e.target.value)} className={sel} style={selStyle} aria-label="Layout">
            <option value="force">Force</option>
            <option value="layered">Layered</option>
          </select>
        </label>
        <span className="ml-auto flex items-center gap-1">
          <ToolButton label="Zoom in" icon={Plus} onClick={() => zoom(1.3)} />
          <ToolButton label="Zoom out" icon={Minus} onClick={() => zoom(1 / 1.3)} />
          <ToolButton label="Fit to view" icon={Maximize2} onClick={() => fit()} />
          <ToolButton label="Reset filters" icon={RotateCcw} onClick={() => reset()} />
        </span>
      </div>

      <div className="relative">
        <div ref={ref} role="img" aria-label="Repository dependency graph" className="h-[520px] w-full rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }} />
        <div className="pointer-events-none absolute bottom-2 left-2 max-w-[70%] rounded-md border px-2.5 py-1.5 text-[11px]" style={{ borderColor: COLORS.borderDefault, backgroundColor: `${COLORS.bg}ee`, color: COLORS.textSecondary }}>
          {hover?.type === 'node' && (
            <span>
              <b className="font-mono" style={{ color: COLORS.textPrimary }}>{hover.n.id}</b> · fan-in {hover.n.fan_in} · fan-out {hover.n.fan_out} · {hover.n.n_findings} finding(s)
              {hover.n.in_cycle ? ' · in an import cycle' : ''}{hover.n.roles.length ? ` · ${hover.n.roles.join(', ')}` : ''}
            </span>
          )}
          {hover?.type === 'edge' && (
            <span>
              <b className="font-mono" style={{ color: COLORS.textPrimary }}>{hover.e.source.split('/').pop()} → {hover.e.target.split('/').pop()}</b> · {hover.e.kinds.join(' + ')}
              {hover.e.calls ? ` · ${hover.e.calls} call(s): ${hover.e.call_names.slice(0, 3).map((c) => c.name).join(', ')}` : ''}{hover.e.weak ? ' · weak (type-only / deferred import)' : ''}
            </span>
          )}
          {!hover && <span>Scroll to zoom · drag to pan · click a file for its analysis · solid = import-time, dashed = weak · diamond = hub · double red border = in a cycle · bigger = more connected</span>}
        </div>
      </div>
    </div>
  )
}
