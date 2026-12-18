import { useEffect, useRef } from 'react'
import { COLORS, GRAPH_FONT } from '../constants'

/**
 * Orbitable 3D version of a graph. Pure view: the caller owns the data and the
 * selection. three.js and 3d-force-graph load on first use, so the 2D app
 * never pays for them.
 *
 * nodes: { id, label, color, size, ring?, showLabel? }   links: { source, target, color, semantic? }
 */
export default function Graph3D({ nodes, links, selectedId, onSelect, className = '' }) {
  const hostRef = useRef(null)
  const apiRef = useRef(null) // promise of { g, THREE, SpriteText } | null when WebGL is missing
  const onSelectRef = useRef(onSelect)
  const selectedRef = useRef(selectedId)
  useEffect(() => { onSelectRef.current = onSelect }, [onSelect])

  useEffect(() => {
    let dead = false
    let ro
    let graph
    apiRef.current = (async () => {
      const [{ default: ForceGraph3D }, THREE, { default: SpriteText }] = await Promise.all([
        import('3d-force-graph'), import('three'), import('three-spritetext'),
      ])
      const host = hostRef.current
      if (dead || !host) return null
      try {
        graph = ForceGraph3D()(host)
      } catch {
        return null // no WebGL: the 2D graph stays available
      }
      const sized = () => graph.width(host.clientWidth).height(host.clientHeight)
      sized()
      let refit
      ro = new ResizeObserver(() => {
        sized()
        clearTimeout(refit)
        refit = setTimeout(() => graph.zoomToFit(300, 50), 250)
      })
      ro.observe(host)

      const ringMat = (color) => new THREE.MeshBasicMaterial({ color })
      const make = (n) => {
        const group = new THREE.Group()
        const r = n.size
        group.add(new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), new THREE.MeshLambertMaterial({ color: n.color })))
        if (n.ring) {
          const ring = new THREE.Mesh(new THREE.TorusGeometry(r * 1.45, r * 0.16, 8, 32), ringMat(n.ring))
          ring.lookAt(0, 0, 1)
          group.add(ring)
        }
        if (n.id === selectedRef.current) {
          group.add(new THREE.Mesh(new THREE.SphereGeometry(r * 1.7, 18, 12),
            new THREE.MeshBasicMaterial({ color: COLORS.textPrimary, transparent: true, opacity: 0.14 })))
        }
        if (n.showLabel) {
          const label = new SpriteText(n.label, 5, COLORS.textPrimary)
          label.fontFace = GRAPH_FONT
          label.fontWeight = '500'
          label.backgroundColor = 'rgba(255,255,255,0.85)'
          label.padding = 1.2
          label.borderRadius = 2
          label.position.y = -(r + 4)
          group.add(label)
        }
        return group
      }

      graph
        .backgroundColor(COLORS.surface2)
        .showNavInfo(false)
        .nodeLabel((n) => n.label)
        .nodeThreeObject(make)
        .linkColor((l) => l.color)
        .linkOpacity(0.6)
        .linkWidth((l) => (l.semantic ? 1.1 : 0.3))
        .linkDirectionalArrowLength((l) => (l.semantic ? 3.5 : 0))
        .linkDirectionalArrowRelPos(1)
        .onNodeClick((n) => {
          onSelectRef.current?.(n.id)
          const d = 45
          const k = 1 + d / Math.hypot(n.x, n.y, n.z || 1)
          graph.cameraPosition({ x: n.x * k, y: n.y * k, z: (n.z || 0) * k }, n, 700)
        })
        .onBackgroundClick(() => onSelectRef.current?.(null))
        .cooldownTicks(140)
        .onEngineStop(() => graph.zoomToFit(500, 50))
      graph.d3Force('link')?.distance((l) => (l.semantic ? 70 : 22))
      graph.d3Force('charge')?.strength(-70).distanceMax(110)
      return { g: graph }
    })()

    return () => {
      dead = true
      ro?.disconnect()
      graph?._destructor?.()
    }
  }, [])

  // new data restarts the layout; a selection change only redraws the node shapes
  useEffect(() => {
    apiRef.current?.then((api) => {
      if (!api) return
      api.g.graphData({ nodes: nodes.map((n) => ({ ...n })), links: links.map((l) => ({ ...l })) })
    })
  }, [nodes, links])

  useEffect(() => {
    selectedRef.current = selectedId
    apiRef.current?.then((api) => api?.g.nodeThreeObject(api.g.nodeThreeObject()))
  }, [selectedId])

  return <div ref={hostRef} className={className} role="img" aria-label="3D graph. Drag to orbit, scroll to zoom, click a node to inspect it." />
}
