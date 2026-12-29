import { useEffect, useRef, useState } from 'react'
import grid from '../data/steering.json'
import SimilarityAxis from './SimilarityAxis'
import { LINKS } from '../theme'

function Row({ id, rank, current, playing, loading, progress, toggle }) {
  const track = grid.tracks[id]
  const active = current && playing
  const bins = track.peaks.filter((v, i) => i % 2 === 0).map((v, i) => (v + track.peaks[i * 2 + 1]) / 2)
  return (
    <button
      className="record"
      data-playing={active}
      aria-busy={current && loading}
      aria-label={(active ? 'Pause ' : 'Play ') + track.title + ' by ' + track.artist}
      onClick={() => toggle(id)}
    >
      <span className="transport-icon">
        <svg width="15" height="15" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
          <path d={active ? 'M3 2h3v12H3zm7 0h3v12h-3z' : 'M3 1v14l11-7z'} />
        </svg>
      </span>
      <span className="record-meta">
        <strong>{track.title}</strong>
        <span>{current && loading ? 'Loading preview…' : track.artist}</span>
      </span>
      <svg viewBox="0 0 192 36" preserveAspectRatio="none" aria-hidden="true" className="envelope">
        {bins.map((v, i) => {
          const h = 1 + 15 * (v / 255) ** 2
          return (
            <path
              key={i}
              d={'M' + (3 + 6 * i) + ' ' + (18 - h) + 'v' + 2 * h}
              stroke={current && progress > i / 32 ? 'var(--blue)' : 'currentColor'}
              strokeWidth="3.2"
              strokeLinecap="round"
            />
          )
        })}
      </svg>
      <small>{rank ? '0' + rank : 'Seed'}</small>
    </button>
  )
}

export default function SteerExplorer() {
  const [choice, setChoice] = useState(0)
  const [index, setIndex] = useState(16)
  const [selected, setSelected] = useState(null)
  const [loading, setLoading] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState(false)
  const [progress, setProgress] = useState(0)
  const audio = useRef(null)
  const [clips, setClips] = useState(null)
  useEffect(() => {
    fetch(import.meta.env.BASE_URL + 'lenses/playback.json')
      .then((r) => r.json())
      .then((data) => setClips(data.audio))
      .catch(() => setError(true))
  }, [])
  const { steps, prompt, seed } = grid.examples[choice]
  const rows = [seed, ...steps[index].results]
  function stop() {
    audio.current.pause()
    setLoading(false)
    setPlaying(false)
    setSelected(null)
    setProgress(0)
    setError(false)
  }
  function toggle(id) {
    if (!clips) {
      setError(true)
      return
    }
    const player = audio.current
    if (id !== selected || player.error) {
      stop()
      setSelected(id)
      player.src = clips.base_url + encodeURIComponent(id) + clips.extension
    } else if (!player.paused) {
      player.pause()
      return
    }
    setLoading(true)
    player.play().catch((e) => {
      if (e.name !== 'AbortError') {
        setLoading(false)
        setError(true)
      }
    })
  }
  return (
    <>
      <div className="example-title">
        <h2>Listen to an example</h2>
        <label>
          Concept
          <select
            value={choice}
            onChange={(e) => {
              stop()
              setChoice(Number(e.target.value))
            }}
          >
            {grid.examples.map((entry, i) => (
              <option key={entry.seed} value={i}>
                {entry.prompt}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p>Pick a concept, play its starting track and drag the curve to change the search.</p>
      <SimilarityAxis
        steps={steps}
        index={index}
        prompt={prompt}
        onChange={(i) => {
          if (selected && selected !== seed && !steps[i].results.includes(selected)) stop()
          setIndex(i)
        }}
      />
      <audio
        ref={audio}
        preload="none"
        onPlaying={() => {
          setPlaying(true)
          setLoading(false)
        }}
        onPause={() => {
          setPlaying(false)
          setLoading(false)
        }}
        onEnded={() => setProgress(0)}
        onError={() => {
          setLoading(false)
          setError(true)
        }}
        onTimeUpdate={(e) =>
          setProgress(e.target.currentTime / (e.target.duration || clips?.duration || 30))
        }
      />
      <div className="records">
        {rows.map((id, rank) => (
          <Row
            key={id}
            id={id}
            rank={rank}
            current={selected === id}
            playing={playing}
            loading={loading}
            progress={progress}
            toggle={toggle}
          />
        ))}
      </div>
      {error && <p role="alert">This preview couldn’t load. Try another track or open the live demo.</p>}
      <div className="notes">
        <details>
          <summary>How we chose these tracks</summary>
          <p>
            We ran the search at 21 strengths for each example using Adam and a sparse autoencoder with
            20 active features on average. The curve shows cosine similarity between the edited query and
            the concept text. At zero, we decode the starting song without editing its features.
          </p>
          <p>
            We show three Music4All matches per step, excluding the starting artist and repeated artists
            or recordings. The same song can stay near the top for several steps. Previews last up to 30
            seconds.
          </p>
        </details>
        <a href={LINKS.demo}>Try your own search ↗</a>
      </div>
    </>
  )
}
