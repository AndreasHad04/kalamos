/* two pictures of the same sheet on top of each other and a line between them */
(async function () {
  const $ = id => document.getElementById(id), clamp = (v, a, b) => Math.min(Math.max(v, a), b)
  const SHEETS = await fetch('sheets.json').then(r => r.json())
  const NAMES = { scan: 'Scan', reader_v5: 'Reader V5', studio: 'Studio', kalamos_s: 'KALAMOS S', kalamos_l: 'KALAMOS L', label: 'Drawn by hand' }
  const SHORT = { scan: 'Scan', reader_v5: '<span class="wide">Reader </span>V5', studio: 'Studio', kalamos_s: 'S', kalamos_l: 'L', label: '<span class="wide">By </span>hand' }
  const SIDES = ['left', 'right']
  const view = $('view'), stage = $('stage'), line = $('line'), picture = { left: $('left'), right: $('right') }
  const show = { left: 'scan', right: 'kalamos_l' }, buttons = {}, ready = {}
  let s = SHEETS[0], k = 1, x = 0, y = 0, cut = 0.35, size = [0, 0], timer = 0

  const file = n => `sheets/${s.id}/${n}.webp`
  const least = () => Math.min(size[0] / s.w, size[1] / s.h)          // the whole sheet in the window
  const most = () => Math.max(3, least())

  function draw() {
    const [w, h] = size, W = s.w * k, H = s.h * k
    x = W < w ? (w - W) / 2 : clamp(x, w - W, 0)
    y = H < h ? (h - H) / 2 : clamp(y, h - H, 0)
    stage.style.transform = `translate(${x}px, ${y}px) scale(${k})`
    picture.right.style.clipPath = `inset(0 0 0 ${clamp((cut * w - x) / k, 0, s.w)}px)`
    line.style.left = cut * w + 'px'
    line.setAttribute('aria-valuenow', Math.round(cut * 100))
    const mm = k * 1000 / s.um, n = [1, 2, 5, 10, 20].filter(v => v * mm <= 150).pop() || 1
    $('ruler').firstElementChild.style.width = n * mm + 'px'
    $('ruler').lastElementChild.textContent = n + ' mm'
  }

  function zoom(px, py, f) {                                          // around a point of the window
    const n = clamp(k * f, least(), most())
    x = px - (px - x) * n / k
    y = py - (py - y) * n / k
    k = n
    draw()
  }

  function start(at) {                                                // [column, row, scale], or the whole sheet (on a narrow window a part of it, where most ink was drawn by hand)
    const fill = Math.max(size[0] / s.w, size[1] / s.h)
    k = clamp(at ? at[2] : fill > 2 * least() ? fill / 1.5 : least(), least(), most())
    x = size[0] / 2 - (at ? at[0] : s.start[0]) * k
    y = size[1] / 2 - (at ? at[1] : s.start[1]) * k
    draw()
  }

  function words() {
    for (const side of SIDES) {
      const n = show[side], a = s.auc[n]
      $('tag-' + side).innerHTML = NAMES[n] + (a ? ` <b>${a.toFixed(3)}</b>` : '')
      for (const m in NAMES) buttons[side + m].setAttribute('aria-pressed', m === n)
    }
    const drawn = SIDES.some(q => show[q] === 'label')
    $('where').textContent = `${s.title}, ${s.cm[0]} x ${s.cm[1]} cm. ` + (drawn
      ? 'By hand: black is ink, paper is blank, grey is where nobody judged.'
      : 'The numbers are the area under the ROC curve on this sheet.')
  }

  async function fetchPicture(url) {
    if (ready[url]) return true
    const p = new Image()
    p.src = url
    try {
      await p.decode()
    } catch (e) {
      return false
    }
    ready[url] = p
    return true
  }

  async function load(side) {
    const url = file(show[side])
    words()
    const there = await fetchPicture(url)
    $('note').textContent = there ? '' : 'A picture did not load, please try again.'
    if (!there || file(show[side]) !== url) return                    // or something else was chosen meanwhile
    picture[side].src = url
    picture[side].alt = `${NAMES[show[side]]}, ${s.title}`
  }

  async function open(id, at) {
    s = SHEETS.find(q => q.id === id) || SHEETS[0]
    const mine = s
    $('sheet').value = s.id
    view.classList.add('wait')
    stage.style.width = s.w + 'px'
    stage.style.height = s.h + 'px'
    start(at)
    await Promise.all(SIDES.map(load))
    if (mine !== s) return
    view.classList.remove('wait')
    for (const n in NAMES) if (mine === s) await fetchPicture(file(n))   // the others in the background, so that changing them is quick
  }

  const link = () => '#' + [s.id, show.left, show.right, [(size[0] / 2 - x) / k, (size[1] / 2 - y) / k].map(Math.round).concat(k.toFixed(3)).join(','), cut.toFixed(2)].join('/')
  function remember() {                                               // the address always leads back to this view
    clearTimeout(timer)
    timer = setTimeout(() => history.replaceState(null, '', link()), 300)
  }
  function fromAddress() {
    const [id, l, r, at, c] = decodeURIComponent(location.hash.slice(1)).split('/')
    if (!SHEETS.some(q => q.id === id)) return [SHEETS[0].id]
    if (l in NAMES) show.left = l
    if (r in NAMES) show.right = r
    if (c > 0 && c < 1) cut = +c
    const p = (at || '').split(',').map(Number)
    return [id, p.length === 3 && p.every(v => v > 0 && isFinite(v)) ? p : undefined]
  }

  for (const side of SIDES) for (const n in NAMES) {
    const b = buttons[side + n] = document.createElement('button')
    b.type = 'button'
    b.innerHTML = SHORT[n]
    b.title = `${NAMES[n]} ${side} of the line`
    b.onclick = () => {
      show[side] = n
      load(side)
      remember()
    }
    $('pick-' + side).append(b)
  }
  for (const q of SHEETS) $('sheet').append(new Option(q.name, q.id))
  $('sheet').onchange = e => {
    open(e.target.value)
    remember()
  }

  const at = e => {
    const b = view.getBoundingClientRect()
    return [e.clientX - b.left, e.clientY - b.top]
  }
  const zoomBy = (p, f) => {
    zoom(p[0], p[1], f)
    remember()
  }
  const middle = () => [size[0] / 2, size[1] / 2]
  const fingers = new Map()
  view.addEventListener('pointerdown', e => {
    if (e.button || e.target.closest('button, #line')) return
    view.setPointerCapture(e.pointerId)
    fingers.set(e.pointerId, at(e))
  })
  view.addEventListener('pointermove', e => {
    if (!fingers.has(e.pointerId)) return
    const mid = q => [0, 1].map(i => q.reduce((a, b) => a + b[i], 0) / q.length)
    const wide = q => q.length < 2 ? 1 : Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]) || 1
    const before = [...fingers.values()]
    fingers.set(e.pointerId, at(e))
    const after = [...fingers.values()], a = mid(before), b = mid(after)
    x += b[0] - a[0]
    y += b[1] - a[1]
    zoomBy(b, wide(after) / wide(before))
  })
  for (const n of ['pointerup', 'pointercancel']) view.addEventListener(n, e => fingers.delete(e.pointerId))
  view.addEventListener('dblclick', e => {
    if (!e.target.closest('button, #line')) zoomBy(at(e), 2)
  })
  view.addEventListener('wheel', e => {
    e.preventDefault()
    zoomBy(at(e), Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : e.deltaMode ? 0.05 : 0.002)))
  }, { passive: false })

  const move = c => {
    cut = clamp(c, 0.02, 0.98)
    draw()
    remember()
  }
  line.addEventListener('pointerdown', e => {
    e.preventDefault()
    line.setPointerCapture(e.pointerId)
    line.focus({ preventScroll: true })
  })
  line.addEventListener('pointermove', e => {
    if (line.hasPointerCapture(e.pointerId)) move(at(e)[0] / size[0])
  })
  line.addEventListener('keydown', e => {
    const d = { ArrowLeft: -0.02, ArrowRight: 0.02 }[e.key]
    if (!d) return
    e.preventDefault()
    move(cut + d)
  })
  $('in').onclick = () => zoomBy(middle(), 1.5)
  $('out').onclick = () => zoomBy(middle(), 1 / 1.5)
  $('whole').onclick = () => zoomBy(middle(), 0)

  $('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText($('command').textContent.trim())
      $('copy').textContent = 'Copied'
    } catch (e) {
      getSelection().selectAllChildren($('command'))
    }
    setTimeout(() => $('copy').textContent = 'Copy', 1500)
  }

  size = [view.clientWidth, view.clientHeight]
  new ResizeObserver(() => {                                          // the middle of the window stays where it is
    const [w, h] = size
    size = [view.clientWidth, view.clientHeight]
    x += (size[0] - w) / 2
    y += (size[1] - h) / 2
    zoom(size[0] / 2, size[1] / 2, 1)
  }).observe(view)
  open(...fromAddress())
})()
