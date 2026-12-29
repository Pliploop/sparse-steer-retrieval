const { chromium } = require('playwright')
const local = process.env.SITE_URL || 'http://localhost:4173/sparse-steer-retrieval/'
async function check() {
  const b = await chromium.launch({ executablePath: process.env.CHROME_BIN || undefined })
  try {
    const p = await b.newPage({ viewport: { width: 1400, height: 900 } })
    await p.route('**/*', (r) => (r.request().resourceType() === 'media' ? r.abort() : r.continue()))
    p.on('pageerror', (e) => errors.push(e.message))
    const assert = require('node:assert/strict')
    const errors = []

    p.setDefaultTimeout(30000)
    const fixture = Buffer.alloc(44 + 8000 * 30)
    fixture.write('RIFF')
    fixture.writeUInt32LE(fixture.length - 8, 4)
    fixture.write('WAVEfmt ', 8)
    fixture.writeUInt32LE(16, 16)
    fixture.writeUInt16LE(1, 20)
    fixture.writeUInt16LE(1, 22)
    fixture.writeUInt32LE(8000, 24)
    fixture.writeUInt32LE(8000, 28)
    fixture.writeUInt16LE(1, 32)
    fixture.writeUInt16LE(8, 34)
    fixture.write('data', 36)
    fixture.writeUInt32LE(fixture.length - 44, 40)
    fixture.fill(128, 44)
    await p.route('**/*.mp3', (r) =>
      r.fulfill({
        contentType: 'audio/wav',
        headers: { 'Access-Control-Allow-Origin': '*' },
        body: fixture,
      }),
    )
    const L = (s) => p.locator(s),
      click = (s) => L(s).first().click()
    const wait = async (fn) => p.waitForFunction(fn)
    await p.goto(local)
    await L('.record').first().waitFor()
    const grid = require('../website/src/data/steering.json')
    await L('#method img[src$="method.png"]').waitFor({ state: 'attached' })
    await p.emulateMedia({ reducedMotion: 'reduce' })
    await wait(() => document.querySelector('.print').disabled)
    assert.equal(await L('.phrase').textContent(), 'more guitar.')
    await p.emulateMedia({ reducedMotion: 'no-preference' })
    await wait(() => !document.querySelector('.print').disabled)
    await click('.print')
    const paused = await L('.phrase').getAttribute('style')
    await p.waitForTimeout(140)
    assert.equal(await L('.phrase').getAttribute('style'), paused)
    await click('.print')
    for (let i = 0; i < grid.examples.length; i++) {
      const { seed, steps } = grid.examples[i]
      await L('#examples select').selectOption(String(i))
      let results = new Set()
      for (let j = 0; j <= 20; j++) {
        await L('input[type=range]').press(j ? 'ArrowRight' : 'Home')
        const list = await L('.record strong').allTextContents()
        const step = steps[j]
        assert.deepEqual(
          list,
          [seed, ...step.results].map((id) => grid.tracks[id].title),
        )
        if (j) {
          const previous = steps[j - 1]
          const changes = await L('.movement').evaluateAll((els) =>
            els.map((el) => [el.dataset.direction, el.textContent]),
          )
          for (const [k, id] of step.results.entries()) {
            const diff = step.matches[id] - previous.matches[id]
            const before = previous.results.indexOf(id)
            assert.equal(changes[k * 2][0], diff > 0 ? 'up' : diff < 0 ? 'down' : 'flat')
            const shown = Number(changes[k * 2][1].replace('−', '-'))
            assert(Math.abs(shown - diff) <= 0.000501 && Math.sign(shown) === Math.sign(diff))
            const [direction, label] = changes[k * 2 + 1]
            assert.equal(direction, before < 0 || before > k ? 'up' : before < k ? 'down' : 'flat')
            assert.equal(
              label,
              before < 0 ? 'New' : before === k ? '—' : (before > k ? '↑' : '↓') + Math.abs(before - k),
            )
          }
        }
        assert.equal(list.length, 4)
        assert.equal(new Set(list).size, 4)
        results.add(list.join(','))
      }
      assert.ok(results.size >= 10)
    }
    console.log('PASS 189 steering steps')
    await click('.record')
    await wait(() => document.querySelector('audio').currentTime > 0)
    await click('.record')
    await wait(() => document.querySelector('audio').paused)
    await L('.record').nth(1).click()
    await wait(() => !document.querySelector('audio').paused)
    await L('#examples select').selectOption('0')
    assert(await L('audio').evaluate((a) => a.paused))
    await p.mouse.move(0, 0)
    await click('nav button')
    for (let width of [320, 375, 390, 410, 650, 768, 1024, 1400]) {
      await p.setViewportSize({ width, height: 850 })
      const plot = await L('.graph').boundingBox()
      const playlist = await L('.records').boundingBox()
      assert(Math.abs(plot.width - plot.height) < 1)
      assert(width > 700 ? playlist.x >= plot.x + plot.width : playlist.y >= plot.y + plot.height)
      assert(
        await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        'overflow ' + width,
      )
    }
    await L('#examples').evaluate((e) => e.scrollIntoView({ behavior: 'instant' }))
    const graph = await L('.graph').boundingBox()
    await p.mouse.move(graph.x + graph.width * 0.8, graph.y + graph.height * 0.5)
    await p.mouse.down()
    await p.mouse.move(graph.x + 0.2 * graph.width, graph.y + graph.height * 0.5, { steps: 10 })
    await p.mouse.up()
    assert.equal(await L('.graph input').inputValue(), '4')
    await L('.graph input').press('End')
    await L('.graph input').press('ArrowLeft')
    assert.equal(await L('.records-head span').first().textContent(), 'Change from α 1.500')
    console.log('PASS home layout, drag and player')
    await p.goto(local + 'lenses/')
    await wait(() => document.querySelectorAll('.map-card.result').length === 10)
    const ranks = () => L('#map-canvas').getAttribute('data-neighbours')
    const before = await ranks()
    // At medium zoom, short envelopes must leave crowded songs as dots.
    await L('#map-zoom').evaluate((el) => {
      el.value = Math.log2(2.25)
      el.dispatchEvent(new Event('input'))
    })
    await wait(() => {
      const waves = document.querySelector('#music-waveforms').dataset
      const zoom = Number(document.querySelector('#space-world').dataset.zoom)
      return (
        Math.abs(zoom - 2.25) < 0.01 &&
        +waves.renderedCount > 0 &&
        +waves.renderedCount < +waves.viewportCount
      )
    })
    assert(await L('#player').evaluate((el) => getComputedStyle(el).backdropFilter.includes('blur')))
    await p.mouse.move(730, 380)
    await p.mouse.down()
    await p.mouse.move(790, 405, { steps: 10 })
    await p.mouse.up()
    assert(await L('#clip-audio').evaluate((a) => a.paused))
    assert.equal(await ranks(), before)
    await click('#reset-map')
    await wait(() => document.querySelector('#space-world').dataset.zoom === '1.000')
    console.log('PASS medium zoom, glass player and pan without playback')
    await click('#projection')
    await wait(() => location.search.includes('map=anchor'))
    assert.equal(await ranks(), before)
    await click('#projection')
    await wait(() => !location.search.includes('map=anchor'))
    await click('#player-play')
    await wait(() => document.querySelector('#clip-audio').currentTime > 0)
    await click('[title="Next track"]')
    await wait(
      () =>
        document.querySelector('#player').dataset.playing === 'true' &&
        document.querySelector('#player').dataset.track ===
          JSON.parse(document.querySelector('#map-canvas').dataset.neighbours)[0],
    )
    await L('.clip-timeline input').press('ArrowRight')
    await click('[title="Locate current track"]')
    await wait(() => +document.querySelector('#music-waveforms').dataset.renderedCount > 0)
    await p.waitForTimeout(1000)

    await click('#player-play')
    await wait(() => document.querySelector('#clip-audio').paused)
    await click('#reset-map')
    await wait(() => document.querySelector('#space-world').dataset.zoom === '1.000')
    await click('#groups-toggle')
    await wait(() => document.querySelector('#cluster-labels').dataset.visible === 'true')
    await click('#groups-toggle')
    await click('#search-toggle')
    await L('#search').fill('Stevie Wonder')
    await click('.search-hit')
    await click('#lens-select-trigger')
    await p.keyboard.press('ArrowDown')
    await p.keyboard.press('Enter')
    await click('[data-basis=sparse]')
    await wait(() => location.search.includes('basis=sparse'))
    await click('#settings-toggle')
    await click('#compare-toggle')
    await wait(() => document.querySelectorAll('.map-card.base').length > 0)
    await p.keyboard.press('Escape')
    console.log('PASS projections, search, transport, sparse, full comparison')
    const n = await p.evaluate(async () => {
      const data = (path) => fetch('./data/' + path).then((r) => r.json())
      const manifest = await data('manifest.json'),
        catalog = await data('catalog.json'),
        refs = await data('reference.json')
      const worker = new Worker('./search-worker.js', { type: 'module' })
      let id = 0
      function rpc(type, value) {
        return new Promise((resolve, reject) => {
          worker.onmessage = ({ data }) =>
            data.error ? reject(Error(data.error)) : resolve(data.result)
          worker.postMessage({ id: ++id, type, ...value })
        })
      }
      await rpc('init', { manifest, catalog })
      for (const ref of refs) {
        const view = await data(manifest.views[ref.view])
        const res = await rpc('retrieve', {
          seed: ref.seed,
          view: { ...view, key: ref.view },
          compare: false,
        })
        if (
          !res.results.every(
            ({ score, index }, i) => index === ref.indices[i] && Math.abs(score - ref.scores[i]) < 3e-5,
          )
        )
          throw Error(ref.view)
      }
      worker.terminate()
      return refs.length
    })
    console.log('PASS Python reference rankings and scores:', n)
    await p.goto(local + 'lenses/explanation.html')
    assert(await p.evaluate(() => document.body.scrollHeight > innerHeight))
    assert.deepEqual(errors, [])
    console.log('PASS no exceptions')
  } finally {
    await b.close()
  }
}
check().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
