import { useState } from 'react'
import { LINKS } from '../theme'

export default function Nav() {
  const [dark, setDark] = useState(
    () => typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark',
  )
  function toggle() {
    const theme = dark ? 'light' : 'dark'
    document.documentElement.dataset.theme = theme
    localStorage.setItem('ssr-theme', theme)
    setDark(!dark)
  }
  return (
    <header>
      <nav className="wrap">
        <a href="#top" className="brand">
          <svg
            width="28"
            height="28"
            viewBox="0 0 28 28"
            aria-hidden="true"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
          >
            <path d="M4 4v20M14 4v20M24 4v20" strokeWidth="1" />
            <path d="M0 17h8m2-9h8m2 6h8" strokeWidth="4" />
          </svg>
          <span>Sparse Steerable Retrieval</span>
        </a>
        <a className="wide" href="#examples">
          Listen
        </a>
        <a className="wide" href="#method">
          Method
        </a>
        <a className="wide" href="#results">
          Results
        </a>
        <a className="wide" href={LINKS.paper}>
          Paper ↗
        </a>
        <a href={import.meta.env.BASE_URL + 'lenses/'}>Music Lenses ↗</a>
        <button onClick={toggle} aria-label={dark ? 'Use light theme' : 'Use dark theme'}>
          <svg
            width="18"
            height="18"
            viewBox="0 0 18 18"
            fill="none"
            stroke="currentColor"
            aria-hidden="true"
          >
            <circle cx="9" cy="9" r="7" />
            <path d="M9 2a7 7 0 0 0 0 14Z" fill="currentColor" />
          </svg>
        </button>
      </nav>
    </header>
  )
}
