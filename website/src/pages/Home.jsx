import Nav from '../components/Nav'
import SteerHeadline from '../components/SteerHeadline'
import Affiliations from '../components/Affiliations'
import SteerExplorer from '../components/SteerExplorer'
import ErrorBoundary from '../components/ErrorBoundary'
import { LINKS } from '../theme'

const asset = (path) => import.meta.env.BASE_URL + path

function Features({ label, values, change }) {
  return (
    <div>
      <svg viewBox="0 0 220 90" aria-hidden="true">
        {values.map((h, i) => (
          <g key={i}>
            <rect x={i * 10 + 3} y={80 - h} width="5" height={h} fill="currentColor" />
            {change[i] && (
              <rect
                x={i * 10 + 3}
                y={80 - h - change[i]}
                width="5"
                height={change[i]}
                fill="var(--blue)"
              />
            )}
          </g>
        ))}
      </svg>
      <span>{label}</span>
    </div>
  )
}

function Method() {
  const seed = [2, 2, 17, 2, 2, 45, 2, 2, 2, 9, 2, 2, 31, 2, 2, 2, 2, 2, 53, 2, 2, 2]
  const edit = { 2: 32, 9: 53, 15: 28 }
  return (
    <section id="method">
      <h2>How the search works</h2>
      <div className="columns">
        <p>
          A music search engine represents each song as a list of numbers, called an embedding. It finds
          similar songs by looking for nearby embeddings.
        </p>
        <p>
          We use a sparse autoencoder to split an embedding into features. Only a few are active for each
          song. To ask for more guitar, we need to know which features to turn up.
        </p>
      </div>
      <figure>
        <div
          className="diagram"
          role="img"
          aria-label="Schematic. Add the features associated with electric guitar to the starting song’s sparse code, then decode the new query."
        >
          <Features label="Starting song" values={seed} change={{}} />
          <b>+</b>
          <Features label="“Electric guitar”" values={seed.map(() => 2)} change={edit} />
          <b>=</b>
          <Features label="Edited search" values={seed} change={edit} />
        </div>
        <figcaption>
          In this example, blue marks the features we turn up. We decode the edited values and search
          again. The recording stays the same. <a href={asset('method.png')}>Full diagram ↗</a>
        </figcaption>
      </figure>
      <div className="columns explain">
        <div>
          <h3>Which features matter?</h3>
          <p>
            The baseline, Discover-Then-Name (DTN), ranks individual features by how closely they match
            the words “electric guitar”.
          </p>
          <p>
            We look for a combination of features that reconstructs the text embedding and resembles the
            codes we see in music. We call this sparse inversion.
          </p>
          <p>
            We tested two ways to solve it. Adam works through the full model. FISTA uses the linear
            decoder and runs fast enough for the <a href={LINKS.demo}>live demo</a>.
          </p>
        </div>
        <figure>
          <video
            src={asset('ssr-walkthrough.mp4')}
            poster={asset('ssr-walkthrough-poster.jpg')}
            controls
            playsInline
            preload="none"
            aria-label="Walkthrough of sparse steerable retrieval"
          />
          <figcaption>Watch how we turn a description into a search control.</figcaption>
        </figure>
      </div>
    </section>
  )
}

function Results() {
  return (
    <section id="results">
      <h2>What changes in the results?</h2>
      <div className="columns result">
        <div>
          <h3>Editing one attribute can change others</h3>
          <p>
            When we ask for more guitar, the search might also return louder music. We measured how much
            the target attribute changed and how far the results drifted on other tags.
          </p>
          <p>
            At comparable levels of drift, sparse inversion generally gave us stronger edits than DTN.
            The size of the gain depends on the metric and the direction of the edit.
          </p>
          <p className="caption">
            Solid lines show amplification. Dashed lines show suppression. The right column measures how
            closely the queries resemble audio embeddings.
          </p>
        </div>
        <a className="plot" href={asset('pareto_tradeoff.png')}>
          <img
            loading="lazy"
            src={asset('pareto_tradeoff.png')}
            width="1282"
            height="1100"
            alt="Trade-offs between the target edit, drift in other tags and audio plausibility for DTN, Adam and FISTA"
          />
        </a>
      </div>
      <h3>Do the features show up in real songs?</h3>
      <p>
        We checked how often songs with a given tag activate the features we picked for that tag. Across
        the sparsity levels we tested, both inversion methods found more of those features than DTN.
      </p>
      <figure>
        <a className="plot" href={asset('bundle_recall.png')}>
          <img
            loading="lazy"
            src={asset('bundle_recall.png')}
            width="1400"
            height="771"
            alt="Recall and hit rate by sparsity level for Adam, FISTA and DTN"
          />
        </a>
        <figcaption>
          Recall measures the fraction of selected features active in a song. A hit means at least one
          was active. Open either figure for a closer look.
        </figcaption>
      </figure>
      <p>
        We also trained a simple classifier on the selected features to predict the tag. It scored about
        0.50 AUROC with DTN and 0.65 to 0.80 with inversion.{' '}
        <a href={LINKS.paper}>Read the evaluation ↗</a>
      </p>
    </section>
  )
}

export default function Home() {
  return (
    <div id="top">
      <Nav />
      <main className="wrap">
        <section className="hero">
          <a className="venue" href={LINKS.conference}>
            ISMIR 2026
          </a>
          <SteerHeadline />
          <p>
            Start with a song. Describe what you’d like to hear more or less of, and we’ll use that to
            find the next one.
          </p>
          <div className="resources">
            <a className="primary" href="#examples">
              Try steering ↓
            </a>
            <a href={LINKS.paper}>Paper</a>
            <a href={LINKS.github}>Code</a>
            <a href={LINKS.huggingface}>Model</a>
            <a href={LINKS.demo}>Live demo ↗</a>
          </div>
          <Affiliations />
        </section>
        <section id="examples">
          <ErrorBoundary label="Listening examples">
            <SteerExplorer />
          </ErrorBoundary>
        </section>
        <Method />
        <Results />
        <footer>
          <div>
            <h3>Citation</h3>
            <p>
              Julien Guinot, Alain Riou, Elio Quinton and György Fazekas.{' '}
              <a href={LINKS.paper}>
                Steering dense music retrieval with open-vocabulary concept discovery
              </a>
              . ISMIR 2026.
            </p>
            <a href={asset('citation.bib')} download>
              Download BibTeX
            </a>
          </div>
          <div className="logos">
            <img
              src={asset('img/qmul.svg')}
              width="104"
              height="31"
              alt="Centre for Digital Music, Queen Mary University of London"
            />
            <img
              src={asset('img/umg.svg')}
              width="74"
              height="32"
              alt="Music & Audio Machine Learning Lab, Universal Music Group"
            />
          </div>
        </footer>
      </main>
    </div>
  )
}
