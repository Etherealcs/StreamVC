'use strict'
// The assistant's page: the connection, playing and interrupting answers, the conversation,
// the calendar and who is speaking. The character itself moves in avatar.js.

const MOODS = {gentle: '温柔', happy: '开心', excited: '惊喜', serious: '认真', sorry: '抱歉'}
const useRtc = new URLSearchParams(location.search).get('transport') === 'rtc'

let link // the connection, see connectWebSocket and connectRtc
let ready = false
let closing = false
let missing = '' // why the assistant cannot start here
let turn = 0 // of the answer in progress; what belongs to an older one is dropped
let requested = 0 // messages sent that begin a new turn, and how many of them arrived
let acknowledged = 0
let active = false // an answer is being made or spoken
let done = false // it is complete, though maybe still playing
let answer // the element its words are written to

// ---- small things on the page

const avatar = () => (window.avatar && !$('stage').hidden ? window.avatar : null)
const speaking = () => (useRtc ? performance.now() < rtcEnd : playing.size > 0)

function statusLine(text) {
  $('status').textContent = text
  document.body.classList.toggle('talking', active || speaking())
}
function idle() {
  statusLine(mic ? '正在聆听' : '准备就绪')
}

let tipTimer
/** A line above the conversation. */
function tip(text, {lasting = false, settings = false} = {}) {
  clearTimeout(tipTimer)
  $('tip').textContent = text
  if (settings) $('tip').append(el('a', {href: '#settings'}, '前往设置'))
  if (text && !lasting) tipTimer = setTimeout(() => ($('tip').textContent = ''), 9000)
}
function label(name, warming = false) {
  $('model').textContent = name + (warming ? '（加载中）' : '')
  $('model').title = name
}
function command(type, params = {}) {
  if (!ready) return
  if (['stop', 'clear', 'text'].includes(type)) params.request = ++requested
  link.send(JSON.stringify({type, ...params}))
}
function enable(value) {
  ready = value
  const controls = ['send', 'input', 'clear', 'cut', 'mic'].map($)
  for (const control of [...controls, ...document.querySelectorAll('.prompts button')]) {
    control.disabled = !value
  }
}
enable(false)

// ---- the conversation

function scrollEnd() {
  $('chat').scrollTop = $('chat').scrollHeight
}
function add(line) {
  $('welcome').hidden = true
  $('chat').append(line)
  if ($('chat').children.length > 100) $('chat').children[1].remove()
  scrollEnd()
}
/** A new line, with the name of who says it. Returns the element for the words. */
function message(text, kind) {
  const words = el('p', {}, text)
  const speaker = {user: '我', reply: role?.name ?? '助手'}[kind]
  add(el('div', {className: 'line ' + kind}, speaker && el('b', {}, speaker), words))
  return words
}

let card = null // the calendar change waiting for a yes
let cardTimer
function confirmCard(change) {
  settle('')
  const what = {add: '新增日程', move: '修改日程', remove: '删除日程'}
  const rows = change.items.map(item => {
    const when = item.was ? `${item.was} → ${item.when}` : item.when
    return el('p', {}, what[item.kind], el('strong', {}, item.title), el('span', {}, when))
  })
  const button = (text, said, className = '') =>
    el('button', {type: 'button', className, onclick: () => send(said)}, text)
  const foot = el('div', {}, button('确认', '确认', 'strong'), button('取消', '不用了'))
  card = el('div', {className: 'line card'}, el('div', {}, ...rows), foot)
  add(card)
  cardTimer = setTimeout(() => settle('已过期'), change.timeout * 1000)
}
function settle(text) {
  clearTimeout(cardTimer)
  if (card) {
    card.lastChild.textContent = text
    card.classList.add('settled')
  }
  card = null
}
function agenda(events) {
  const cells = (...texts) => el('tr', {}, ...texts.map(text => el('td', {}, text)))
  const rows = events.map(one => cells(one.day, `${one.time} – ${one.end}`, one.title))
  $('agenda').replaceChildren(...(rows.length ? rows : [cells('暂无日程', '', '')]))
  $('count').textContent = events.length || ''
}
function metrics(of = {}) {
  if (of.first) $('trace').hidden = false
  $('backend').textContent = (of.backend || '—') + (of.speculative ? '，预生成' : '')
  for (const name of ['asr', 'ttft', 'tts', 'first']) $(name).textContent = of[name] ?? '—'
  $('full').textContent = of.answer ?? '—' // later than the first sound if a tool was used
}

// ---- sound out

let output // AudioContext
let volume // its GainNode
let next = 0 // when the next piece starts, on the clock of ``output``
const playing = new Set()

let remote // <audio> of the WebRTC connection
let rtcEnd = 0
let rtcTimer
let rtcDelay = 0.06
const rtcMouth = new Map()

/** Quieter while it is decided whether the user interrupts. */
function duck(value) {
  if (remote) remote.volume = value ? 0.18 : 1
  if (volume) volume.gain.setTargetAtTime(value ? 0.18 : 1, output.currentTime, 0.012)
}
/** Browsers allow sound only after a click or a key. */
function unlock() {
  remote?.play().catch(() => {})
  output ??= new AudioContext()
  if (!volume) {
    volume = output.createGain()
    volume.connect(output.destination)
  }
  if (output.state === 'suspended') output.resume()
}
function stop() {
  duck(false)
  avatar()?.hush()
  rtcMouth.clear()
  for (const source of playing) {
    source.onended = null
    source.stop()
    source.disconnect()
  }
  playing.clear()
  next = 0
  done = false
  if (remote) {
    rtcEnd = 0
    clearTimeout(rtcTimer)
    remote.muted = true // for what is still in the jitter buffer
    setTimeout(() => (remote.muted = false), 150)
  }
  if (active) message('已中断', 'notice')
  active = false
  answer = null
  $('draft').textContent = ''
}
function finish() {
  if (!done || speaking()) return
  if (!useRtc) command('played', {turn})
  done = false
  active = false
  idle()
  if (!useRtc) avatar()?.mood('idle')
}
function play(clip) {
  const samples = new Int16Array(Uint8Array.from(atob(clip.pcm), c => c.charCodeAt(0)).buffer)
  const buffer = output.createBuffer(1, samples.length, clip.rate)
  const channel = buffer.getChannelData(0)
  for (let i = 0; i < channel.length; i++) channel[i] = samples[i] / 32768

  const late = output.currentTime - next
  if (!playing.size && !clip.lead && active && next && late > 0.1 && late < 3) avatar()?.yield()
  next = Math.max(output.currentTime + 0.02 + (clip.lead || 0), next)

  const source = output.createBufferSource()
  source.buffer = buffer
  source.connect(volume)
  source.onended = () => {
    if (!playing.delete(source)) return
    source.disconnect()
    command('segment', {turn: clip.turn, index: clip.segment})
    finish()
  }
  playing.add(source)
  avatar()?.say(clip.mouth, next, buffer.duration, clip.mood)
  source.start(next)
  next += buffer.duration
  statusLine('正在回答')
}
/** Over WebRTC the sound comes by itself; only its length is known here. */
function rtcPlay(clip) {
  rtcMouth.set(clip.segment, clip)
  const now = performance.now()
  rtcEnd = Math.max(now, rtcEnd) + (clip.samples / clip.rate) * 1000
  clearTimeout(rtcTimer)
  rtcTimer = setTimeout(finish, rtcEnd - now + 150)
  statusLine('正在回答')
}

// ---- what the server says

const HANDLERS = {
  ready(m) {
    voices = m.voices || []
    enable(true)
    casting(m.roles || [])
    $('online').textContent = '已连接'
    label(m.model, true)
    idle()
    setupViews.add(showStarter)
    follows().catch(() => {})
  },
  warm() {
    label($('model').title)
  },
  voice_ready() {
    describe(role?.style)
  },
  warning(m) {
    if (setup && !setup.ready) return // the page offers the download instead
    tip(m.text, {lasting: true, settings: /模型|设置|接口|Ollama/.test(m.text)})
  },
  missing(m) {
    missing = m.text
  },
  playing(m) {
    const clip = rtcMouth.get(m.segment)
    rtcMouth.delete(m.segment)
    const start = performance.now() / 1000 + m.in / 1000 + rtcDelay
    if (clip) avatar()?.say(clip.mouth, start, clip.samples / clip.rate, clip.mood)
  },
  probe() {
    duck(true)
    avatar()?.attend(true)
    statusLine('检测到插话')
  },
  resume(m) {
    duck(false)
    avatar()?.attend(false)
    if (m.reason === 'backchannel') avatar()?.nod()
    if (m.reason === 'uncertain') {
      tip('未识别出打断意图，继续播放。可说「暂停」或点击「打断」。')
    }
    $('draft').textContent = ''
    if (speaking()) statusLine('正在回答')
    else idle()
  },
  partial(m) {
    $('draft').textContent = m.text
    if (!active) avatar()?.mood('listen')
  },
  hold(m) {
    $('draft').textContent = m.text.replace(/[。，,.]$/, '') + '…'
    statusLine('等待说完')
    avatar()?.mood('listen')
  },
  user(m) {
    active = true
    hintHeadphones()
    message(m.text, 'user')
    metrics()
    statusLine('正在思考')
    avatar()?.mood('think')
  },
  tool(m) {
    const about = m.args ? `（${m.args}）` : ''
    message(`${m.ok === false ? '调用失败' : '已调用'}：${m.text}${about}`, 'tool')
    answer = null
  },
  confirm(m) {
    confirmCard(m)
    answer = null
  },
  settled(m) {
    settle(m.done ? '已完成' : '未执行')
    if (m.done) avatar()?.nod()
  },
  agenda(m) {
    agenda(m.events)
  },
  delta(m) {
    answer ??= message('', 'reply')
    answer.textContent += m.text
    scrollEnd()
    if (!speaking()) statusLine('正在思考')
  },
  audio(m) {
    metrics(m.metrics)
    const name = answer?.previousSibling
    if (name && MOODS[m.mood] && !name.dataset.mood) name.dataset.mood = MOODS[m.mood]
    if (useRtc) rtcPlay(m)
    else play(m)
  },
  done() {
    done = true
    finish()
  },
  error(m) {
    stop()
    avatar()?.mood('idle')
    message(m.text, 'notice')
    idle()
  },
}
function reset(m) {
  turn = m.turn
  if (m.merge) {
    // The user went on talking: the last message was only the first half of it.
    active = false
    ;[...document.querySelectorAll('.user')].pop()?.remove()
  }
  stop()
  idle()
  if (m.state === '准备就绪') return
  statusLine(m.state)
  metrics()
  avatar()?.mood(m.state === '识别中' ? 'think' : 'listen')
}
function onEvent(m) {
  if (m.request) acknowledged = Math.max(acknowledged, m.request)
  if (m.turn < turn) return
  const always = ['warning', 'voice_ready', 'warm']
  if (acknowledged < requested && !always.includes(m.type)) return
  if (m.type === 'reset') reset(m)
  else HANDLERS[m.type]?.(m)
}

// ---- the connection

function onClosed(busy) {
  if (closing) return
  closing = true
  enable(false)
  stop()
  closeMic()
  $('online').textContent = '已断开'
  $('model').textContent = ''
  $('retry').hidden = false
  statusLine(busy ? '会话数已达上限，请稍后重试' : missing ? '服务未就绪' : '连接已断开')
  if (missing) tip(missing, {lasting: true})
}
function connectWebSocket() {
  const socket = new WebSocket(`ws://${location.host}/voice`)
  socket.onopen = () => socket.send(token)
  socket.onmessage = event => onEvent(JSON.parse(event.data))
  socket.onclose = event => onClosed(event.code === 1013)
  return {
    send: text => socket.send(text),
    sendPcm: data => socket.send(data),
    buffered: () => socket.bufferedAmount,
    close: () => socket.close(),
  }
}
async function connectRtc() {
  const pc = new RTCPeerConnection({iceServers: []})
  let emitted = 0
  let waited = 0
  const watch = setInterval(async () => {
    // How long sound stays in the jitter buffer before it is heard: the mouth has to wait.
    if (pc.connectionState === 'closed') return clearInterval(watch)
    for (const stats of (await pc.getStats()).values()) {
      if (stats.type !== 'inbound-rtp' || stats.kind !== 'audio') continue
      if (!(stats.jitterBufferEmittedCount > emitted)) continue
      const each = (stats.jitterBufferDelay - waited) / (stats.jitterBufferEmittedCount - emitted)
      rtcDelay = each + (output?.outputLatency || 0.02)
      emitted = stats.jitterBufferEmittedCount
      waited = stats.jitterBufferDelay
    }
  }, 1000)
  const channel = pc.createDataChannel('events')
  const audio = pc.addTransceiver('audio', {direction: 'sendrecv'})
  remote = new Audio()
  remote.autoplay = true
  pc.ontrack = event => {
    remote.srcObject = event.streams[0] ?? new MediaStream([event.track])
    remote.play().catch(() => {})
  }
  channel.onmessage = event => onEvent(JSON.parse(event.data))
  channel.onclose = () => onClosed(false)
  pc.onconnectionstatechange = () => {
    if (['failed', 'closed'].includes(pc.connectionState)) onClosed(false)
  }
  await pc.setLocalDescription(await pc.createOffer())
  await new Promise(gathered => {
    if (pc.iceGatheringState === 'complete') return gathered()
    pc.onicegatheringstatechange = () => pc.iceGatheringState === 'complete' && gathered()
    setTimeout(gathered, 3000)
  })
  const reply = await fetch('/api/rtc/offer', {
    method: 'POST',
    headers: {'content-type': 'application/json', 'x-session': token},
    body: JSON.stringify({type: 'offer', sdp: pc.localDescription.sdp}),
  })
  if (!reply.ok) {
    onClosed(reply.status === 409)
    if (reply.status === 501) tip((await reply.json()).detail, {lasting: true})
    return
  }
  await pc.setRemoteDescription(await reply.json())
  return {
    pc,
    sender: audio.sender,
    send: text => channel.send(text),
    buffered: () => 0,
    close() {
      channel.close()
      pc.close()
    },
  }
}

// ---- the microphone

let mic = null // MediaStream
let inputCtx
let level = 0

function micLook(on) {
  $('mic').firstElementChild.textContent = on ? '关闭麦克风' : '开启麦克风'
  $('mic').classList.toggle('active', on)
  $('mic').setAttribute('aria-pressed', on)
}
let hinted = false
function hintHeadphones() {
  if (hinted || !mic) return
  hinted = true
  tip('建议佩戴耳机，避免扬声器回声影响识别。')
}
function closeMic() {
  if (useRtc) link?.sender.replaceTrack(null).catch(() => {})
  mic?.getTracks().forEach(track => track.stop())
  mic = null
  inputCtx?.close()
  inputCtx = null
  micLook(false)
}
async function openMic() {
  const audio = {channelCount: 1, echoCancellation: true, noiseSuppression: true}
  const stream = await navigator.mediaDevices.getUserMedia({audio})
  if (!ready) return stream.getTracks().forEach(track => track.stop())
  mic = stream
  if (useRtc) await link.sender.replaceTrack(stream.getAudioTracks()[0])
  inputCtx = new AudioContext({sampleRate: 16000})
  await inputCtx.audioWorklet.addModule('/static/pcm.js')
  const capture = new AudioWorkletNode(inputCtx, 'capture')
  capture.port.onmessage = event => {
    if (!ready || mic !== stream) return
    if (!useRtc && link.buffered() > 65536) {
      closeMic()
      command('stop')
      message('音频积压，已关闭麦克风', 'notice')
      return
    }
    const pcm = new Int16Array(event.data)
    level = Math.min(1, Math.sqrt(pcm.reduce((sum, x) => sum + x * x, 0) / 512) / 3800)
    if (!useRtc) link.sendPcm(event.data)
  }
  inputCtx.createMediaStreamSource(mic).connect(capture).connect(inputCtx.destination)
  await inputCtx.resume()
  micLook(true)
  if (!active) idle()
}
function showLevel() {
  $('level').style.transform = `scaleX(${mic ? level.toFixed(3) : 0})`
  if (mic && level > 0.22 && !active && !speaking()) avatar()?.mood('listen')
  level *= 0.93
  requestAnimationFrame(showLevel)
}
requestAnimationFrame(showLevel)

// ---- who is speaking

let voices = [] // as offered by the server
let roles = []
let role = null
let voice = '' // as told to the server

/** The line below the name: how the voice sounds, or that it is still loading. */
function describe(text = '') {
  $('style').textContent = text
}
function useVoice(id) {
  if (id === voice) return
  voice = id
  if (voices.length < 2) return
  if (id !== 'vits') describe('正在加载音色')
  command('voice', {value: id})
}
/** Put the chosen character on the stage. */
function wear() {
  const stage = window.avatar
  if (!stage || !role || $('stage').hidden) return
  const wanted = role
  stage.clock = useRtc
    ? () => performance.now() / 1000
    : () => (output ? output.currentTime - (output.outputLatency || output.baseLatency || 0) : 0)
  $('stage').classList.add('waiting')
  stage.show(role).then(
    shown => {
      if (shown && role === wanted) $('stage').classList.remove('waiting')
    },
    () => tip('角色模型加载失败，语音功能不受影响。'),
  )
}
function pick(chosen) {
  if (chosen === role) return
  const first = !role
  role = chosen
  try {
    localStorage.role = role.id
  } catch {}
  $('name').textContent = role.name
  describe(role.style)
  document.documentElement.style.setProperty('--tint', role.tint)
  $('poster').src = role.portrait
  if (!first && (active || speaking())) {
    // Never finish an answer in someone else's voice.
    stop()
    command('stop')
    idle()
  }
  drawCast()
  useVoice(role.voice)
  wear()
}
function drawCast() {
  $('cast').replaceChildren(
    ...roles.map(one => {
      const using = one === role
      const picture = el('img', {src: one.portrait, alt: ''})
      const name = el('div', {}, el('b', {}, one.name), el('span', {}, using ? '使用中' : ''))
      const button = el('button', {type: 'button'}, picture, name, el('span', {}, one.style))
      button.dataset.id = one.id
      if (using) button.setAttribute('aria-current', 'true')
      button.onclick = () => {
        location.hash = 'chat'
        pick(one)
      }
      return button
    }),
  )
}
function casting(list) {
  if (roles.length || !list.length) return
  roles = list
  $('who').hidden = false
  $('swap').hidden = roles.length < 2
  present(shown())
  let saved
  try {
    saved = localStorage.role
  } catch {}
  pick(roles.find(one => one.id === saved) || roles[0])
}
function present(on) {
  $('stage').hidden = !on
  watched()
}
/** Draw the character only while it can be seen. */
function watched() {
  if (window.avatar) window.avatar.visible = !$('stage').hidden && !$('chat-page').hidden
}
function shown() {
  try {
    return localStorage.stage !== 'off'
  } catch {
    return true
  }
}
/** From the settings. */
function showStage(on) {
  try {
    localStorage.stage = on ? 'on' : 'off'
  } catch {}
  if (!roles.length) return
  window.avatar?.hush(true)
  present(on)
  wear()
}

// ---- the pages: conversation, characters, calendar, settings

const PAGES = ['chat', 'cast', 'calendar', 'settings']
function turnTo() {
  const page = PAGES.find(name => '#' + name === location.hash) || 'chat'
  for (const name of PAGES) $(name + '-page').hidden = name !== page
  for (const link of document.querySelectorAll('.side nav a')) {
    if (link.hash === '#' + page) link.setAttribute('aria-current', 'page')
    else link.removeAttribute('aria-current')
  }
  watched()
  if (page === 'settings' && window.openSettings) openSettings()
}
window.addEventListener('hashchange', turnTo)
turnTo()

// ---- what the user does

function send(text) {
  if (!text.trim() || !ready) return
  unlock()
  stop()
  command('text', {text})
  $('input').value = ''
}
document.querySelector('form').onsubmit = event => {
  event.preventDefault()
  send($('input').value)
}
for (const button of document.querySelectorAll('.prompts button')) {
  button.onclick = () => send(button.textContent)
}
$('mic').onclick = async () => {
  if (mic) {
    closeMic()
    command('stop')
    stop()
    idle()
    return
  }
  unlock()
  $('mic').disabled = true
  try {
    await openMic()
  } catch {
    closeMic()
    message('无法访问麦克风，请检查设备和浏览器权限', 'notice')
  } finally {
    $('mic').disabled = !ready
  }
}
$('cut').onclick = () => {
  stop()
  settle('未执行')
  command('stop')
  idle()
}
$('clear').onclick = () => {
  stop()
  settle('')
  command('clear')
  metrics()
  document.querySelectorAll('.line').forEach(line => line.remove())
  $('welcome').hidden = false
}
$('retry').onclick = () => location.reload()

window.addEventListener('avatar', event => {
  watched()
  if (event.detail) {
    $('stage').classList.add('waiting')
    tip('当前浏览器不支持 WebGL，无法显示 3D 角色，语音功能不受影响。')
  } else wear()
})
window.addEventListener('pagehide', () => {
  closing = true
  closeMic()
  stop()
  link?.close()
  output?.close()
})
window.addEventListener('pageshow', event => {
  if (event.persisted) location.reload()
})

if (useRtc) {
  connectRtc().then(
    made => (link = made),
    () => onClosed(false),
  )
} else link = connectWebSocket()
