import { useEffect, useRef, useState } from 'react'

const phrases = ['more guitar', 'less bass', 'more piano', 'softer vocals']
const ease = (t) => (1 - Math.cos(Math.PI * Math.max(0, Math.min(t, 1)))) / 2

// Type, steer away from centre, hold, return, erase.
function Phrase({ time }) {
  const text = phrases[Math.floor(time / 4.5) % phrases.length]
  const t = time % 4.5
  const count = Math.min(text.length, Math.floor(t / 0.045), Math.ceil((4.5 - t) / 0.024))
  const direction = text.startsWith('more') ? 1 : -1
  const amount = direction * (ease((t - 0.9) / 0.95) - ease((t - 3.15) / 0.7))
  const split = text.indexOf(' ') + 1
  const typed = text.slice(0, count)
  return (
    <span
      className="phrase"
      data-typing={count < text.length}
      style={{ '--position': 50 + 44 * amount + '%' }}
    >
      {typed.slice(0, split)}
      <span style={{ fontSize: 1 + amount * 0.21 + 'em', opacity: 0.85 + amount * 0.15 }}>
        {typed.slice(split)}
        {count === text.length && '.'}
      </span>
    </span>
  )
}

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
  const [elapsed, setElapsed] = useState(0.65)
  const [paused, setPaused] = useState(false)
  const [reduced, setReduced] = useState(false)
  const phase = useRef(0.65)
  useEffect(() => {
    const media = matchMedia('(prefers-reduced-motion: reduce)')
    const update = () => setReduced(media.matches)
    update()
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [])
  useEffect(() => {
    const canvas = ref.current
    let visible = true,
      frame,
      last = 0,
      painted = 0,
      time = phase.current
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting
    })
    observer.observe(canvas)
    function tick(now) {
      const dt = now - last
      if (visible) {
        time += Math.min(dt, 60) / 1000
        phase.current = time
        setElapsed(time)
        if (now - painted > 65) {
          draw(canvas, time)
          painted = now
        }
      }
      last = now
      frame = requestAnimationFrame(tick)
    }
    const repaint = () => draw(canvas, time)
    const theme = new MutationObserver(repaint)
    theme.observe(document.documentElement, { attributeFilter: ['data-theme'] })
    repaint()
    if (!paused && !reduced) frame = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      theme.disconnect()
    }
  }, [paused, reduced])
  return (
    <>
      <h1 aria-label="Find music like this, with more guitar.">
        Find music like this,
        <br />
        with <Phrase time={reduced ? 1.9 : elapsed} />
      </h1>
      <button
        className="print"
        disabled={reduced}
        onClick={() => setPaused(!paused)}
        aria-label={paused ? 'Resume headline and illustration' : 'Pause headline and illustration'}
        aria-pressed={paused}
      >
        <canvas ref={ref} width="272" height="206" />
        <small aria-hidden="true">{paused ? '▶' : 'Ⅱ'}</small>
      </button>
    </>
  )
}
