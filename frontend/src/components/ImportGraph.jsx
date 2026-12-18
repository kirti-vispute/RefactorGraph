import cytoscape from 'cytoscape'
import dagre from 'cytoscape-dagre'
import { useEffect, useRef } from 'react'
import { COLORS } from '../constants'

cytoscape.use(dagre)

function nodeColor(n) {
  if (n.status && n.status !== 'ok') return COLORS.danger
  if (n.n_flagged >= 3) return '#FF6B6B'
  if (n.n_flagged > 0) return COLORS.warning
  return COLORS.accent
}

// File-level import graph: node = module file, edge = "imports". Red/amber =
// files that contain flagged smells, so the dependency hubs that are also
// smelly stand out.
export default function ImportGraph({ files, edges, onSelect, selectedPath }) {
  const ref = useRef(null)
  const cyRef = useRef(null)

  useEffect(() => {
    const connected = new Set(edges.flatMap((e) => [e.source, e.target]))
    const nodes = files.filter((f) => connected.has(f.path))
    if (!ref.current || nodes.length === 0) return undefined
    const cy = cytoscape({
      container: ref.current,
      elements: [
        ...nodes.map((f) => ({
          data: { id: f.path, label: f.path.split('/').pop(), color: nodeColor(f), size: 14 + Math.min(f.n_flagged || 0, 8) * 3 },
        })),
        ...edges.map((e) => ({ data: { id: `${e.source}->${e.target}`, source: e.source, target: e.target } })),
      ],
      layout: { name: 'dagre', rankDir: 'LR', nodeSep: 18, rankSep: 80, animate: false },
      minZoom: 0.2, maxZoom: 3, wheelSensitivity: 0.3,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(color)', width: 'data(size)', height: 'data(size)', label: 'data(label)', color: COLORS.textPrimary,
            'font-family': 'var(--font-mono)', 'font-size': 9, 'text-valign': 'bottom', 'text-margin-y': 3,
            'text-outline-width': 2, 'text-outline-color': COLORS.bg, 'border-width': 1.5, 'border-color': COLORS.bg,
          },
        },
        {
          selector: 'edge',
          style: { width: 1, 'line-color': COLORS.borderStrong, 'target-arrow-color': COLORS.textMuted, 'target-arrow-shape': 'triangle', 'curve-style': 'bezier', opacity: 0.7, 'arrow-scale': 0.8 },
        },
        { selector: 'node:selected', style: { 'border-color': COLORS.accentHover, 'border-width': 3 } },
      ],
    })
    cy.on('tap', 'node', (evt) => onSelect?.(evt.target.id()))
    cyRef.current = cy
    return () => { cy.destroy(); cyRef.current = null }
  }, [files, edges, onSelect])

  useEffect(() => {
    const cy = cyRef.current
    if (!cy) return
    cy.nodes().unselect()
    if (selectedPath) cy.getElementById(selectedPath).select()
  }, [selectedPath])

  if (edges.length === 0) {
    return (
      <div className="flex h-48 items-center justify-center rounded-[10px] border text-[13px]" style={{ borderColor: COLORS.borderDefault, color: COLORS.textMuted, backgroundColor: COLORS.surface }}>
        No imports between the analysed files were found.
      </div>
    )
  }
  return (
    <div
      ref={ref} role="img" aria-label="Import dependency graph between repository files"
      className="h-[460px] w-full rounded-[10px] border" style={{ borderColor: COLORS.borderDefault, backgroundColor: COLORS.surface }}
    />
  )
}
