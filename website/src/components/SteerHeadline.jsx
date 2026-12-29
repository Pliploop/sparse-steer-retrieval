import { useEffect, useRef, useState } from 'react'

const words = ['more piano', 'less bass', 'more guitar', 'softer vocals']
function bayer(x, y) {
  let n = 0
  for (let bit = 0; bit < 3; bit++) {
    n = 4 * n + [0, 2, 3, 1][((x >> bit) & 1) + 2 * ((y >> bit) & 1)]
  }
  return (n + 0.5) / 64
}
const thresholds = Array.from({ length: 64 }, (_, i) => bayer(i % 8, i >> 3))

// An abstract, ordered-dither illustration. The measured curve lives in the player.
function draw(canvas, time) {
  const ctx = canvas.getContext('2d')
  const { width: w, height: h } = canvas
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = getComputedStyle(canvas).color
  for (let x = 0; x < w; x++) {
    const u = x / w,
      envelope = Math.sin(Math.PI * u) ** 1.3
    const waves = [0, 1, 2].map((i) => {
      const phase = u * (7 + i * 1.5) + i * 2.4 + time * (i === 1 ? -0.35 : 0.26)
      return [
        h * (0.5 + envelope * (0.225 * Math.sin(phase) + 0.08 * Math.cos(phase * 2.1))),
        h * (0.004 + envelope * (0.055 + 0.035 * Math.cos(phase * 1.5 + time * 0.2))),
      ]
    })
    for (let y = 0; y < h; y++) {
      let v = 0
      for (const [mid, r] of waves) v += Math.exp(-0.5 * ((y - mid) / r) ** 2)
      if (v * (0.38 + 0.62 * envelope) > thresholds[(y % 8) * 8 + (x % 8)]) ctx.fillRect(x, y, 1, 1)
    }
  }
}

export default function SteerHeadline() {
  const ref = useRef(null)
  const [index, setIndex] = useState(0)
  const [paused, setPaused] = useState(false)
  const phase = useRef(0)
  useEffect(() => {
    const canvas = ref.current
    const reduce = matchMedia('(prefers-reduced-motion: reduce)')
    let visible = true,
      frame,
      last = 0,
      time = phase.current
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting
    })
    observer.observe(canvas)
    function tick(now) {
      const dt = now - last
      if (visible && !paused && !reduce.matches && dt > 65) {
        const next = time + Math.min(dt, 100) / 1000
        if (Math.floor(time / 5) !== Math.floor(next / 5)) setIndex((i) => (i + 1) % words.length)
        phase.current = time = next
        draw(canvas, time)
        last = now
      }
      if (!paused && !reduce.matches) frame = requestAnimationFrame(tick)
    }
    const repaint = () => draw(canvas, time)
    const theme = new MutationObserver(repaint)
    theme.observe(document.documentElement, { attributeFilter: ['data-theme'] })
    function start() {
      canvas.parentElement.disabled = reduce.matches
      cancelAnimationFrame(frame)
      repaint()
      if (!paused && !reduce.matches) frame = requestAnimationFrame(tick)
    }
    reduce.addEventListener('change', start)
    start()
    return () => {
      reduce.removeEventListener('change', start)
      cancelAnimationFrame(frame)
      observer.disconnect()
      theme.disconnect()
    }
  }, [paused])
  return (
    <>
      <h1>
        Find music like this,
        <br />
        with <span key={index}>{words[index]}</span>.
      </h1>
      <button
        className="print"
        onClick={() => setPaused(!paused)}
        aria-label={paused ? 'Resume illustration' : 'Pause illustration'}
        aria-pressed={paused}
      >
        <canvas ref={ref} width="272" height="206" />
        <small aria-hidden="true">{paused ? '▶' : 'Ⅱ'}</small>
      </button>
    </>
  )
}
