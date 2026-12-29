import grid from '../data/steering.json'

const scores = grid.examples.flatMap((example) => example.steps.map((step) => step.score))
const min = Math.floor(Math.min(...scores) * 10) / 10
const max = Math.ceil(Math.max(...scores) * 10) / 10
const y = (value) => 95 - (90 * (value - min)) / (max - min)

export default function SimilarityAxis({ steps, index, onChange, prompt }) {
  const { score, alpha } = steps[index]
  const x = (i) => (100 * i) / (steps.length - 1)
  const points = steps.map((s, i) => (i ? 'L' : 'M') + x(i) + ' ' + y(s.score))
  return (
    <div className="chart">
      <div className="readings">
        <span>
          Concept similarity <output>{score.toFixed(3)}</output>
        </span>
        <span>
          Strength <output>α {alpha.toFixed(3)}</output>
        </span>
      </div>
      <div className="graph">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <path
            d={'M0 ' + y(0) + ' H100'}
            stroke="var(--rule)"
            vectorEffect="non-scaling-stroke"
            strokeDasharray="3 4"
          />
          <path
            d={points.join(' ')}
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
            opacity=".3"
          />
          <path
            d={points.slice(0, index + 1).join(' ')}
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        <div
          className="halftone"
          style={{
            clipPath:
              'polygon(0 100%, ' +
              steps.map((s, i) => x(i) + '% ' + y(s.score) + '%').join(',') +
              ',100% 100%)',
          }}
        >
          <div style={{ width: x(index) + '%' }} />
        </div>
        <div className="graph-cursor" style={{ left: x(index) + '%', top: y(score) + '%' }} />
        <input
          type="range"
          min={0}
          max={steps.length - 1}
          step="1"
          value={index}
          onChange={(event) => onChange(Number(event.target.value))}
          aria-label={'Increase ' + prompt}
          aria-valuetext={'Strength ' + alpha + ', similarity ' + score.toFixed(3)}
        />
      </div>
      <div className="endpoints">
        <span>No edit</span>
        <span>More {prompt}</span>
      </div>
    </div>
  )
}
