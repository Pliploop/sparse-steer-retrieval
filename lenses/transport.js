// Extra map controls live outside the study's shared audio player.
export function attachControls(player, space, loadPeaks) {
  const panel = document.querySelector('#player')
  const audio = player.audio
  let queue = [],
    current = null
  function button(label, icon, action) {
    const b = document.createElement('button')
    b.type = 'button'
    b.title = label
    b.setAttribute('aria-label', label)
    b.innerHTML =
      '<svg width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" viewBox="0 0 24 24" aria-hidden="true"><path d="' +
      icon +
      '"/></svg>'
    b.onclick = action
    return b
  }
  function skip(by) {
    const i = queue.findIndex((t) => t.id === current)
    const next = i < 0 ? 0 : (i + by + queue.length) % queue.length
    if (queue[next]) player.play(queue[next])
  }
  const toggle = panel.querySelector('#player-play')
  toggle.before(button('Previous track', 'M5 5v14M19 5 8 12l11 7Z', () => skip(-1)))
  toggle.after(button('Next track', 'M19 5v14M5 5l11 7-11 7Z', () => skip(1)))
  const rail = document.createElement('div')
  rail.className = 'clip-timeline'
  const range = document.createElement('input')
  range.type = 'range'
  range.min = 0
  range.max = 30
  range.step = 0.1
  range.value = 0
  range.setAttribute('aria-label', 'Seek in excerpt')
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('viewBox', '0 0 256 36')
  svg.setAttribute('preserveAspectRatio', 'none')
  svg.setAttribute('aria-hidden', 'true')
  rail.append(svg, range)
  const clock = document.createElement('time')
  panel.append(
    rail,
    clock,
    button(
      'Locate current track',
      'M12 1v5m0 12v5M1 12h5m12 0h5M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
      () => space.locate(current),
    ),
  )
  function stamp(seconds) {
    return Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0')
  }
  function progress() {
    const duration = Number.isFinite(audio.duration) ? Math.min(30, audio.duration) : 30
    range.disabled = !audio.src || !audio.readyState
    range.max = duration
    range.value = range.disabled ? 0 : audio.currentTime
    clock.textContent = stamp(+range.value) + ' / ' + stamp(duration)
    rail.style.setProperty('--position', (100 * range.value) / duration + '%')
  }
  range.oninput = () => {
    audio.currentTime = Number(range.value)
    progress()
  }
  for (const event of ['timeupdate', 'loadedmetadata', 'emptied', 'durationchange'])
    audio.addEventListener(event, progress)
  document.addEventListener('music-lenses-playback', async ({ detail }) => {
    if (!detail.id || current === detail.id) return
    const id = (current = detail.id)
    progress()
    svg.replaceChildren()
    const values = await loadPeaks([id]).catch(() => null)
    const data = values?.get(id)
    if (current !== id || !data) return
    const path = document.createElementNS(svg.namespaceURI, 'path')
    path.setAttribute(
      'd',
      Array.from(data, (v, i) => {
        const h = 1 + 15 * (v / 255) ** 2
        return 'M' + (2 + i * 4) + ' ' + (18 - h) + 'v' + 2 * h
      }).join(' '),
    )
    svg.append(path)
  })
  return {
    setQueue(tracks) {
      queue = tracks
    },
  }
}
