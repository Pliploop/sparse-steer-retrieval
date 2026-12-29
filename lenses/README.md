# Music Lenses

A standalone static page at `/sparse-steer-retrieval/lenses/`, linked from the
project navigation. `npm run build` copies it into `dist/lenses/`.
The existing GitHub Pages workflow publishes it with the rest of the site.
This static package contains no API key or audio file. Exact snippets stream from a separate CPU audio service.

## What runs in the browser

All **109,269 Music4All tracks** can be starting songs. The nine built-in lenses
include controls and retain 80% of member variance. Each has two basis variants:
original MuQ-MuLan text vectors, and decoded vectors from the original Adam
sparse inversion (L0-20 run 66a0caf9, 500 steps, packaged prior).

The selected view downloads its normalized float32 projected embeddings and a
browser worker performs cosine search over the entire corpus. Matrices are
loaded lazily and bounded by a three-view cache. Full-space top ten neighbours
and scores are precomputed for **every** song, avoiding a 224 MB raw-corpus
transfer. These are genuine corpus results, not curated or fabricated examples.
The suggested artists are conveniences; the search field, shuffle and the explicit star action in a map card can select any track.

The data package is divided across independent files. A
visitor downloads the catalog and the selected view, then caption and affinity
shards as needed, rather than the whole package. There is no quantization of
retrieval vectors or prompt affinities. Floating-point score differences of a
few millionths between JavaScript and BLAS are expected.

Both t-SNE and [AnchorMap](https://github.com/jacobgil/anchormap) are fitted to 5,000 fixed tracks per view. Other tracks are
interpolated from eight neighbours. The map shows the fixed sample plus the query, results, representatives and current selection. Select the layout name at the top or use `?map=anchor` to switch from t-SNE. Coordinates are approximate display positions, not
retrieval distances. Optional soft-density group labels reflect caption/metadata profiles; they are separate from retrieval distances and may overlap.

Track captions and original MuQ-MuLan prompt affinities are in 512-track shards.
Attributes use the largest minimum affinity shared by query and candidate,
matching the research app. They remain model estimates. Neither custom axes nor
variance/rank editing are exposed here; those stay in the local research app.

## Playback

The bottom player includes previous/next, play/pause, a seekable envelope, elapsed time and a button that locates the track. A rounded SVG waveform reads live audio samples through Web Audio at 30 Hz;
its animation stops on pause. Reduced motion uses a gentler 10 Hz live meter
instead of freezing the audio visualization. A soft amplitude response preserves
movement in loud clips. The desktop transport is larger; mobile stays compact.
The waveform and a single compositor-animated dot pulse use the current map colour.
The waveform does not trigger map redraws. Optional Spotify audio is not analysed. Cards open on click, focus or tap. Only their explicit star
button changes the starting song.

Zoom into the map to resolve dots into actual frozen clip envelopes. The 64-bin
relative RMS summaries cover all 109,269 clips (7 MB total), loaded from a 320 KB background file and on-demand catalogue shards. The map reserves room for each envelope in projection coordinates once per layout.
An envelope appears when it has at least 28 CSS pixels of horizontal room (22 on phones). Crowded
tracks stay visible as dots. From 1.6×, hover a dot to expand its envelope or tap
it to listen. Static bars use per-track contrast scaling to show changes in level
within a clip. Click or tap a waveform to play or pause. Only the
playing map waveform uses a live SVG, driven by the same samples as the bottom
player; its frames do not redraw the cloud. Info opens track details,
and the star changes the starting song. Mobile long press opens details and never
changes the seed. Dragging or pinching from a waveform cannot start playback.

`playback.json` points to the public Hugging Face audio-only Space
`Pliploop/music-lenses-audio-stream`. It serves the original 30-second MP3 clips
from a read-only mount of the private `Pliploop/music-lenses-audio` dataset.
The individual clips are intentionally public through this endpoint; private
repository visibility does not restrict public playback. No Hub token or SSH
credential is sent to the browser. The service supports HTTP byte ranges and
cross-origin range fetches from the project website.

The default player uses those exact clips without any Spotify iframe. A
`playback.json` with `audio: null` can still enable the explicit Spotify fallback:
an external link or a requested visible widget, never a hidden player.
The source checkout's `concept_lab/hf/` also contains the private full-app Space.

- https://developer.spotify.com/documentation/embeds/references/iframe-api
- https://developer.spotify.com/documentation/embeds/terms

## Regeneration

The public explorer UI lives here. The sibling research checkout generates
the vectors, catalogue, profiles and original layout. Use its data-only export
when refreshing those inputs. Its legacy asset export overwrites this UI.

Run the following from the **public repository root** with the matching
Music4All corpus, NumPy, SciPy, scikit-learn, anchormap 0.4.0 and faiss-cpu.
The export fits both projections, aligns their orientation, and keeps the same
units on both axes. The comparison prints recall@10 on the fitted sample and
512 held-out tracks, distance rank correlation, crowding and extent diagnostics.

```sh
for i in $(seq 0 18); do
  python scripts/compare_maps.py "$SSR_CORPUS_DIR/corpus.npz" --export "$i" --out logs/layouts
done
python scripts/package_maps.py logs/layouts
```

The homepage grid uses the original nine seeds and the L0-20 checkpoint.
Run `PYTHONPATH=.:demo SSR_DEVICE=cpu SSR_INVERSION_METHOD=adam python demo/build_steering_grid.py`
with `SSR_CORPUS_DIR` and `SSR_CHECKPOINT` set in the demo environment.
Rebuild the site with `npm ci && npm run build` inside `website/`.

## Format and provenance

`data/manifest.json` records the model identity, source-corpus count, settings,
version and paths. `catalog.json` contains track IDs/titles/artist indices and
Spotify IDs. Per-view JSON files record eigenvalues, prompts and inversion
diagnostics. Binary matrices are row-major little-endian float32; memberships
are uint8 and full-space neighbour indices are uint32. Rows follow the catalog.
`data/reference.json` contains independent Python ranking/score reference cases.

Run `npm run ssr-check` in the website directory. For browser checks, run
`node scripts/check-website.cjs` from the repository root with Playwright
installed and the built site served under its configured base path. Use
`SITE_URL` to override the default local URL. The script substitutes a silent
fixture for audio and checks the search worker against data/reference.json.
