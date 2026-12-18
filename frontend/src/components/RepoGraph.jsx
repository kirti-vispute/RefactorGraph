import cytoscape from 'cytoscape'
import dagre from 'cytoscape-dagre'
import fcose from 'cytoscape-fcose'
import { Maximize2, Minus, Plus, RotateCcw, Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import Graph3D from './Graph3D'
import { COLORS, EDGE_KIND_COLORS, EDGE_KIND_LABELS, GRAPH_FONT, SEVERITY_COLORS } from '../constants'

cytoscape.use(dagre)
cytoscape.use(fcose)

const PALETTE = ['#4F7A0A', '#0F6B78', '#B5532F', '#4C5C99', '#A67C00', '#7E9B6A', '#C23B52', '#2F3029', '#2E8FA0', '#8A6D3B']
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
const ROLE_COLOR = { hub: '#B5532F', entry: '#4F7A0A', leaf: '#0F6B78', isolated: '#9A978A', none: '#4F7A0A' }

function primaryKind(e) {
  return e.kinds.includes('inherit') ? 'inherit' : e.kinds.includes('call') ? 'call' : 'import'
}

function ToolButton({ label, icon: Icon, onClick }) {
  return (
    <button type="button" onClick={onClick} aria-label={label} title={label} className="rounded-md border p-1.5 transition-colors hover:bg-[#EFECE3]" style={{ borderColor: COLORS.borderDefault, color: COLORS.textSecondary }}>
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
  const [view, setView] = useState('2d')
  const [scene3d, setScene3d] = useState({ nodes: [], links: [] })

  // build once per graph
  useEffect(() => {
    if (!ref.current || graph.nodes.length === 0) return undefined
    const cy = cytoscape({
      container: ref.current,
      elements: [
        ...graph.nodes.map((n) => ({ data: { id: n.id, label: n.label, deg: n.fan_in + n.fan_out, raw: n } })),
        ...graph.edges.map((e) => ({ data: { id: `${e.source}->${e.target}`, source: e.source, target: e.target, kind: primaryKind(e), weak: e.weak ? 1 : 0, w: Math.min(1 + Math.log2(1 + e.weight) * 0.6, 3.5), raw: e } })),
      ],
      minZoom: 0.1, maxZoom: 4, wheelSensitivity: 0.35,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(color)', width: 'mapData(deg, 0, 30, 18, 50)', height: 'mapData(deg, 0, 30, 18, 50)',
            label: 'data(label)', color: COLORS.textPrimary, 'font-family': GRAPH_FONT, 'font-size': 10.5, 'font-weight': 500,
            'text-valign': 'bottom', 'text-margin-y': 6, 'text-background-color': COLORS.surface, 'text-background-opacity': 0.88,
            'text-background-padding': 2, 'text-background-shape': 'roundrectangle', 'min-zoomed-font-size': 7,
            'border-width': 2.5, 'border-color': COLORS.surface, 'transition-property': 'opacity', 'transition-duration': 150,
          },
        },
        { selector: 'node[?hub]', style: { shape: 'diamond', width: 'mapData(deg, 0, 30, 26, 58)', height: 'mapData(deg, 0, 30, 26, 58)' } },
        { selector: 'node[?cyc]', style: { 'border-color': COLORS.danger, 'border-width': 4, 'border-style': 'double' } },
        { selector: 'edge', style: { width: 'data(w)', 'line-color': 'data(color)', 'target-arrow-color': 'data(color)', 'target-arrow-shape': 'triangle', 'curve-style': 'bezier', 'control-point-step-size': 24, opacity: 0.6, 'arrow-scale': 0.8 } },
        { selector: 'edge[?weak]', style: { 'line-style': 'dashed', opacity: 0.4 } },
        { selector: '.hidden', style: { display: 'none' } },
        { selector: '.dim', style: { opacity: 0.12 } },
        { selector: '.faded', style: { opacity: 0.14 } },
        { selector: 'node:selected', style: { 'border-color': COLORS.textPrimary, 'border-width': 4, 'border-style': 'solid', 'underlay-color': COLORS.textPrimary, 'underlay-opacity': 0.12, 'underlay-padding': 7 } },
        { selector: '.match', style: { 'border-color': COLORS.tertiary, 'border-width': 4, 'underlay-color': COLORS.tertiary, 'underlay-opacity': 0.2, 'underlay-padding': 7 } },
      ],
    })
    cy.on('tap', 'node', (evt) => onSelectRef.current?.(evt.target.id()))
    cy.on('tap', (evt) => { if (evt.target === cy) onSelectRef.current?.(null) })
    cy.on('mouseover', 'node', (evt) => {
      setHover({ type: 'node', n: evt.target.data('raw') })
      cy.elements().not(evt.target.closedNeighborhood()).addClass('faded')
    })
    cy.on('mouseover', 'edge', (evt) => setHover({ type: 'edge', e: evt.target.data('raw') }))
    cy.on('mouseout', 'node, edge', () => { setHover(null); cy.elements().removeClass('faded') })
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
    // same files, colours and filters for the 3D view
    setScene3d({
      nodes: visible.nodes().map((n) => ({ id: n.id(), label: n.data('label'), color: n.data('color'), size: 3 + Math.min(n.data('deg'), 30) / 5, ring: n.data('cyc') ? COLORS.danger : null, showLabel: true })),
      links: visible.edges().map((e) => ({ source: e.data('source'), target: e.data('target'), color: e.data('color'), semantic: true })),
    })
    if (visible.nodes().length === 0) return
    const opts = layout === 'layered'
      ? { name: 'dagre', rankDir: 'LR', nodeSep: 16, rankSep: 90, animate: false, fit: true, padding: 24 }
      : { name: 'fcose', quality: 'proof', animate: false, fit: true, padding: 30, randomize: true, nodeDimensionsIncludeLabels: true, packComponents: true, nodeRepulsion: 16000, idealEdgeLength: 150, nodeSeparation: 100, gravity: 0.2 }
    visible.layout(opts).run()
    cy.resize()
    cy.fit(visible, 30)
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

  const legendItems = colorBy === 'severity'
    ? [...Object.entries(SEVERITY_COLORS).map(([k, c]) => [`${k} finding`, c]), ['no findings', COLORS.accent]]
    : colorBy === 'role' ? Object.entries(ROLE_COLOR).filter(([k]) => k !== 'none') : []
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
          <span role="group" aria-label="Graph view" className="mr-1 flex overflow-hidden rounded-md border text-xs font-medium" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}>
            {['2d', '3d'].map((v) => (
              <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)} className="px-2.5 py-1 transition-colors" style={{ backgroundColor: view === v ? COLORS.accent : 'transparent', color: view === v ? '#fff' : COLORS.textSecondary }}>{v.toUpperCase()}</button>
            ))}
          </span>
          {view === '2d' && <>
          <ToolButton label="Zoom in" icon={Plus} onClick={() => zoom(1.3)} />
          <ToolButton label="Zoom out" icon={Minus} onClick={() => zoom(1 / 1.3)} />
          <ToolButton label="Fit to view" icon={Maximize2} onClick={() => fit()} />
          </>}
          <ToolButton label="Reset filters" icon={RotateCcw} onClick={() => reset()} />
        </span>
      </div>

      <div className="relative">
        <div ref={ref} role="img" aria-label="Repository dependency graph" hidden={view === '3d'} className="h-[clamp(380px,62vh,640px)] w-full rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface2, backgroundImage: `radial-gradient(circle at 1px 1px, ${COLORS.borderDefault} 1px, transparent 0)`, backgroundSize: '24px 24px' }} />
        {view === '3d' && (
          <Graph3D nodes={scene3d.nodes} links={scene3d.links} selectedId={selectedPath} onSelect={(id) => onSelect?.(id)} className="h-[clamp(380px,62vh,640px)] w-full overflow-hidden rounded-[10px] border" />
        )}
        <div hidden={!hover} className="pointer-events-none absolute bottom-2 left-2 max-w-[70%] rounded-md border px-2.5 py-1.5 text-[11px]" style={{ borderColor: COLORS.borderDefault, backgroundColor: `${COLORS.bg}ee`, color: COLORS.textSecondary }}>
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
                  </div>
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px]" style={{ color: COLORS.textSecondary }}>
        {legendItems.map(([name, color]) => (
          <span key={name} className="flex items-center gap-1.5"><i className="inline-block h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />{name}</span>
        ))}
        <span style={{ color: COLORS.textMuted }}>Scroll to zoom · drag to pan · click a file for its analysis · dashed = weak link · diamond = hub · double red border = import cycle · bigger = more connected</span>
      </div>
    </div>
  )
}
