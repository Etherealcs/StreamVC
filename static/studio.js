'use strict'
// The studio: turn one's own voice into another, live or for a file. The sound is processed
// by the server; this page chooses, starts, stops and shows.

const RATE = 48000
const GROUPS = [
  ['升调', v => v.kind === 'effect' && v.pitch > 0],
  ['降调', v => v.kind === 'effect' && v.pitch < 0],
  ['原调', v => v.kind === 'effect' && v.pitch === 0],
  ['音色模型', v => v.kind === 'model'],
]
const SLIDERS = [
  ['pitch', '音高', -12, 12, 0, value => `${signed(value)} 半音`],
  ['gain', '音量', 0, 200, 100, value => `${value}%`],
  ['rate', '检索强度', 0, 100, 0, value => `${value}%`],
]

let info // devices and voices
let current // the chosen voice
let mode = 'live'
let file = null
let running = false // live conversion
let busy = false // a file or a sample is being converted

const signed = value => (value > 0 ? `+${value}` : `${value}`.replace('-', '−'))
const chosen = id => $(id).value

// ---- the voices

function row(voice) {
  const choose = el('button', {className: 'voice ' + voice.kind})
  if (voice.kind === 'effect') choose.append(el('span', {}, voice.pitch ? signed(voice.pitch) : ''))
  choose.append(el('b', {}, voice.name), el('small', {title: voice.note}, voice.note))
  choose.setAttribute('aria-pressed', voice === current)
  choose.onclick = () => select(voice)
  const listen = el('button', {className: 'listen'}, '试听')
  listen.setAttribute('aria-label', `试听${voice.name}`)
  listen.onclick = () => select(voice) && preview()
  const item = el('li', {}, choose, listen)
  item.dataset.id = voice.id
  item.classList.toggle('chosen', voice === current)
  return item
}
function draw() {
  $('voices').replaceChildren(
    ...GROUPS.map(([title, belongs]) => {
      const some = info.items.filter(belongs)
      some.sort((a, b) => Math.abs(b.pitch ?? 0) - Math.abs(a.pitch ?? 0))
      const part = el('section', {}, el('h2', {}, title), el('ul', {}, ...some.map(row)))
      if (title === GROUPS.at(-1)[0]) {
        const text = '导入 RVC 模型后，可转换为对应的音色。'
        part.append(el('p', {}, text), el('button', {id: 'add', onclick: importModel}, '导入模型'))
      }
      return part
    }),
  )
  $('name').textContent = current.name
  $('note').textContent = current.note
  controls()
}
function select(voice) {
  if (busy || running) {
    say('请先停止当前任务')
    return false
  }
  quiet()
  current = voice
  localStorage.voice = voice.id
  $('result').replaceChildren()
  draw()
  return true
}

// ---- the controls

function say(text) {
  $('state').textContent = text
}
function controls() {
  if (!info) return
  const blocked = busy || running
  for (const input of document.querySelectorAll('aside :is(input, select), #defaults, #refresh')) {
    input.disabled = blocked
  }
  for (const id of ['original', 'preview']) $(id).disabled = blocked
  $('rate').disabled = blocked || !current.index
  $('rate').parentElement.hidden = !current.index
  $('monitor').disabled = blocked || chosen('sink') !== '@bus'
  $('speaker').hidden = !$('monitor').checked || chosen('sink') !== '@bus'
  $('start').disabled = busy || (mode === 'file' && !file)
  $('start').textContent = running
    ? '停止'
    : busy
      ? '处理中'
      : mode === 'file'
        ? '开始转换'
        : chosen('source') === '@demo'
          ? '使用示例音频测试'
          : '开始变声'
}
function options() {
  return {
    id: current.id,
    pitch: +chosen('pitch'),
    gain: chosen('gain') / 100,
    rate: current.index ? chosen('rate') / 100 : 0,
    gate: $('gate').checked,
    source: chosen('source'),
    sink: chosen('sink'),
    speaker: chosen('speaker'),
    monitor: $('monitor').checked,
    record: $('record').checked,
  }
}
function setMode(value) {
  mode = value
  for (const id of ['live', 'file']) $(id).setAttribute('aria-selected', id === mode)
  $('routing').hidden = mode === 'file'
  $('files').hidden = mode === 'live'
  controls()
}
function fill(id, choices) {
  const before = chosen(id)
  $(id).replaceChildren(...choices.map(([name, value]) => new Option(name, value)))
  if (choices.some(([, value]) => value === before)) $(id).value = before
}
async function load() {
  info = await api('info')
  const known = info.items.find(voice => voice.id === localStorage.voice)
  current = known || info.items.find(voice => voice.id !== 'clean')
  const mics = info.sources.map(name => [name.replace(/^alsa_input\./, ''), name])
  const speakers = info.sinks.map(name => [name.replace(/^alsa_output\./, ''), name])
  fill('source', [...mics, ['内置示例音频', '@demo']])
  fill('sink', [['虚拟麦克风', '@bus'], ...speakers])
  fill('speaker', speakers)
  $('live').hidden = !info.live
  if (!info.live && mode === 'live') setMode('file')
  if (info.live && !mics.length) say('未检测到麦克风')
  draw()
}

// ---- listening to samples

const audio = new Audio()
function quiet() {
  audio.pause()
  for (const id of ['original', 'preview']) $(id).setAttribute('aria-pressed', false)
}
audio.onended = quiet
function play(url, id) {
  quiet()
  audio.src = url
  audio.play()
  $(id).setAttribute('aria-pressed', true)
}
const isPlaying = id => $(id).getAttribute('aria-pressed') === 'true'
const untouched = () =>
  $('gate').checked && SLIDERS.every(([id, , , , value]) => +chosen(id) === value)

async function preview() {
  if (isPlaying('preview')) return quiet()
  if (current.sample && untouched()) return play('/sound/' + current.id, 'preview')
  const made = await convert(new Blob(), true)
  if (made) play('/export/' + made, 'preview')
}

// ---- converting

/** Returns the name of the finished file. */
async function convert(body, sample) {
  quiet()
  busy = true
  controls()
  say(current.kind === 'model' ? '正在加载模型并转换…' : '正在转换…')
  try {
    const query = new URLSearchParams({...options(), sample})
    const made = (await api('convert?' + query, body)).file
    say('')
    return made
  } catch (error) {
    say(error.message)
  } finally {
    busy = false
    controls()
  }
}
function finished(name) {
  const link = el('a', {href: '/export/' + name, download: ''}, '下载 ' + name)
  return [el('audio', {controls: true, src: '/export/' + name, preload: 'none'}), link]
}
async function start() {
  if (running) return api('stop', {})
  $('result').replaceChildren()
  if (mode === 'file') {
    const made = await convert(file, false)
    if (made) $('result').replaceChildren(...finished(made))
    return
  }
  quiet()
  try {
    await api('start', options())
    running = true
    say('正在准备…')
  } catch (error) {
    say(error.message)
  }
  controls()
}
/** The server is asked for the state all the time; that also tells it the page is there. */
async function follow() {
  try {
    const now = await api('status')
    if (now.state !== '已停止') {
      running = true
      paint(now.inwave, now.outwave)
      const seconds = (now.frames / RATE).toFixed(0)
      const target =
        chosen('sink') === '@bus' ? '在目标软件中选择 StreamVC Microphone 作为输入设备。' : ''
      say(now.state === '准备中' ? '正在准备…' : `运行中，${seconds} 秒。${target}`)
      controls()
    } else if (running) {
      running = false
      paint()
      say(now.error || '')
      if (now.saved) $('result').replaceChildren(...finished(now.saved))
      controls()
    }
  } catch (error) {
    say(error.message)
  }
  setTimeout(follow, running ? 180 : 1000)
}
function paint(before = [], after = []) {
  const canvas = $('waves')
  const pen = canvas.getContext('2d')
  const style = getComputedStyle(document.documentElement)
  canvas.hidden = !before.length
  pen.clearRect(0, 0, canvas.width, canvas.height)
  pen.lineWidth = 2.4
  for (const [wave, middle, colour] of [
    [before, 27, '--edge'],
    [after, 82, '--text'],
  ]) {
    pen.strokeStyle = style.getPropertyValue(colour)
    pen.beginPath()
    wave.forEach((value, i) => pen.lineTo(i * 6.3, middle - 25 * Math.max(-1, Math.min(1, value))))
    pen.stroke()
  }
}

// ---- dialogs

function dialog(title, ...content) {
  $('content').replaceChildren(el('h2', {}, title), ...content)
  $('modal').showModal()
}
function importModel() {
  const pick = accept => el('input', {type: 'file', accept})
  const model = pick('.pth')
  const index = pick('.index')
  const note = el('p', {role: 'status'})
  const save = el('button', {className: 'strong'}, '导入')
  save.onclick = async () => {
    if (!model.files[0]) return (note.textContent = '请选择 .pth 文件')
    const form = new FormData()
    form.append('model', model.files[0])
    if (index.files[0]) form.append('idx', index.files[0])
    save.disabled = true
    note.className = ''
    note.textContent = '正在校验…'
    try {
      localStorage.voice = (await api('import', form)).key
      await load()
      $('modal').close()
      say('导入成功')
    } catch (error) {
      note.className = 'bad'
      note.textContent = error.message
      save.disabled = false
    }
  }
  dialog(
    '导入模型',
    el('p', {}, '支持带 F0 的 RVC v1、v2 推理模型。请仅导入来源可信且已获授权的模型。'),
    el('label', {}, '模型权重（.pth）', model),
    el('label', {}, '检索索引（.index，可选）', index),
    note,
    save,
  )
}
async function showSaved() {
  const {saved} = await api('info')
  const text = saved.length ? '最近 25 个文件，保存在 exports 目录。' : '暂无记录'
  dialog('导出记录', el('p', {}, text), ...saved.map(name => el('p', {}, ...finished(name))))
}
function showGuide() {
  const steps = [
    '选择音效或音色模型，点击「试听」预览。',
    '连接麦克风并佩戴耳机，点击「开始变声」。',
    '在游戏或会议软件中选择 StreamVC Microphone 作为输入设备。',
    '切换音效或调整参数前，请先停止。',
  ]
  dialog(
    '使用说明',
    el('ol', {}, ...steps.map(step => el('li', {}, step))),
    el('p', {}, '快捷键：空格 开始/停止，↑ ↓ 切换音效，P 试听。'),
    el('p', {}, '音频仅在本机处理。发布由音色模型生成的音频时，请遵守该模型的使用条款。'),
  )
}

// ---- wiring

for (const [id, name, min, max, value, show] of SLIDERS) {
  const input = el('input', {type: 'range', id, min, max})
  const out = el('output')
  input.defaultValue = value
  input.oninput = () => (out.textContent = show(+input.value))
  input.oninput()
  $('sliders').append(el('label', {}, name, out, input))
}
$('defaults').onclick = () => {
  for (const [id] of SLIDERS) {
    $(id).value = $(id).defaultValue
    $(id).oninput()
  }
  $('gate').checked = true
}
for (const id of ['monitor', 'source', 'sink']) $(id).onchange = controls
for (const id of ['live', 'file']) $(id).onclick = () => setMode(id)
$('original').onclick = () => (isPlaying('original') ? quiet() : play('/sound/zh', 'original'))
$('preview').onclick = preview
$('start').onclick = start
$('refresh').onclick = load
$('history').onclick = showSaved
$('guide').onclick = showGuide
$('close').onclick = () => $('modal').close()

function choose(picked) {
  file = picked || null
  $('fname').textContent = file?.name ?? '点这里选音频，或拖进来'
  controls()
}
$('upload').onchange = event => choose(event.target.files[0])
$('drop').ondragover = event => event.preventDefault()
$('drop').ondrop = event => {
  event.preventDefault()
  choose(event.dataTransfer.files[0])
}
document.onkeydown = event => {
  const typing = event.target.closest('input, select, button, audio')
  if (event.repeat || $('modal').open || !info) return
  if (event.code === 'KeyP') preview()
  if (typing && !event.target.matches('.voice')) return
  if (event.code === 'Space') {
    event.preventDefault()
    start()
  }
  const step = {ArrowUp: -1, ArrowDown: 1}[event.code]
  if (step) {
    event.preventDefault()
    const order = [...document.querySelectorAll('#voices li')].map(item => item.dataset.id)
    const id = order.at((order.indexOf(current.id) + step) % order.length)
    if (select(info.items.find(voice => voice.id === id))) {
      document.querySelector(`#voices li[data-id="${id}"] .voice`).focus()
    }
  }
}
window.onpagehide = () => {
  if (running) fetch('/api/stop', {method: 'POST', headers: {'x-session': token}, keepalive: true})
}
setMode('live')
load().then(follow, error => say(error.message))
