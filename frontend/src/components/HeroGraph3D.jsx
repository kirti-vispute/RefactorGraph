import { useEffect, useRef } from 'react'

// Decorative only: a slowly turning code graph. Colours match the app's node
// types. It never blocks the page: three.js loads lazily, WebGL failure leaves
// an empty box, and reduced-motion users get one still frame.
const COLORS = [0x4f7a0a, 0x0f6b78, 0xb5532f, 0x4c5c99, 0xa67c00]
const N = 46

function rng(seed) { // mulberry32: same graph every load
  let a = seed
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export default function HeroGraph3D({ className = '' }) {
  const hostRef = useRef(null)

  useEffect(() => {
    if (import.meta.env.MODE === 'test') return undefined // jsdom has no WebGL
    let stop = () => {}
    let dead = false
    import('three').then((THREE) => {
      const host = hostRef.current
      if (dead || !host) return
      let renderer
      try {
        renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
      } catch {
        return // no WebGL: decorative, so just skip
      }
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      host.appendChild(renderer.domElement)
      const scene = new THREE.Scene()
      const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100)
      camera.position.set(0, 0, 12)
      scene.add(new THREE.AmbientLight(0xffffff, 1.5))
      const sun = new THREE.DirectionalLight(0xffffff, 1.6)
      sun.position.set(4, 6, 8)
      scene.add(sun)

      const rand = rng(7)
      const pts = Array.from({ length: N }, () => {
        const u = rand() * 2 - 1, th = rand() * Math.PI * 2, rr = 3.4 + rand() * 2.2
        const s = Math.sqrt(1 - u * u)
        return new THREE.Vector3(rr * s * Math.cos(th), rr * u * 0.8, rr * s * Math.sin(th))
      })
      const group = new THREE.Group()
      const geo = new THREE.SphereGeometry(1, 18, 12)
      pts.forEach((p, i) => {
        const m = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: COLORS[i % COLORS.length] }))
        m.position.copy(p)
        m.scale.setScalar(i % 7 === 0 ? 0.42 : 0.2)
        group.add(m)
      })
      // join each node to its two nearest neighbours
      const pos = []
      pts.forEach((p, i) => {
        pts.map((q, j) => [p.distanceTo(q), j]).filter(([, j]) => j !== i).sort((x, y) => x[0] - y[0]).slice(0, 2)
          .forEach(([, j]) => pos.push(p.x, p.y, p.z, pts[j].x, pts[j].y, pts[j].z))
      })
      const lg = new THREE.BufferGeometry()
      lg.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
      group.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x9a978a, transparent: true, opacity: 0.55 })))
      scene.add(group)

      const size = () => {
        const w = host.clientWidth, h = host.clientHeight
        renderer.setSize(w, h)
        camera.aspect = w / Math.max(h, 1)
        camera.updateProjectionMatrix()
      }
      size()
      const ro = new ResizeObserver(size)
      ro.observe(host)

      let mx = 0, my = 0
      const move = (e) => {
        mx = (e.clientX / window.innerWidth - 0.5) * 2
        my = (e.clientY / window.innerHeight - 0.5) * 2
      }
      window.addEventListener('pointermove', move)

      const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
      let raf = 0
      const frame = (t) => {
        group.rotation.y = still ? 0.6 : t * 0.00008
        group.rotation.x = 0.15 + my * 0.12
        group.position.x = mx * 0.4
        renderer.render(scene, camera)
        if (!still) raf = requestAnimationFrame(frame)
      }
      raf = requestAnimationFrame(frame)

      stop = () => {
        cancelAnimationFrame(raf)
        ro.disconnect()
        window.removeEventListener('pointermove', move)
        renderer.dispose()
        geo.dispose()
        lg.dispose()
        renderer.domElement.remove()
      }
    })
    return () => { dead = true; stop() }
  }, [])

  return <div ref={hostRef} aria-hidden="true" className={`pointer-events-none ${className}`} />
}
