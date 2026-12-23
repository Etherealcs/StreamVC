'use strict'
// Downloads, for the conversation page (what is missing before one can talk) and for the
// settings page (models and optional parts). The server does the work (voice_jobs.py).

let setup // as last told by the server
let setupTimer
const setupViews = new Set() // functions that show ``setup``

/** Ask for the state, or start or stop a download; then follow it while it runs. */
async function follows(request) {
  clearTimeout(setupTimer)
  setup = await api('setup', request)
  for (const show of setupViews) show()
  const running = Object.values(setup.jobs).some(job => job.state === 'running')
  if (running) setupTimer = setTimeout(() => follows().catch(() => {}), 700)
}
const download = (id, model = '') => follows({id, model}).catch(error => tip(error.message))
const cancel = id => follows({id, stop: true}).catch(error => tip(error.message))

function amount(bytes) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`
}

/** One thing that can be downloaded. The elements stay, only their contents change. */
class DownloadRow {
  constructor(id, {name, note, size}, model) {
    this.id = id
    this.size = size
    this.state = el('span')
    this.button = el('button', {type: 'button'}, '下载')
    this.bar = el('progress')
    this.told = el('small', {role: 'status'})
    this.under = el('div', {className: 'under', hidden: true}, this.bar, this.told)
    this.button.onclick = () => (this.running ? cancel(id) : download(id, model))
    this.node = el(
      'div',
      {className: 'download'},
      el('div', {}, el('b', {}, name), note && el('small', {}, note)),
      this.state,
      this.button,
      this.under,
    )
  }
  update({there, useless = false}) {
    const job = setup.jobs[this.id]
    const before = this.running
    this.running = job?.state === 'running'
    this.button.hidden = !this.running && (there || useless)
    this.button.textContent = this.running ? '取消' : job && !there ? '重试' : '下载'
    const size = this.size ? amount(this.size) : ''
    this.state.textContent = there ? '已安装' : useless ? '需要 NVIDIA 显卡' : size
    this.under.hidden = !this.running && !job?.error
    this.bar.hidden = !this.running
    if (job?.total) {
      this.bar.max = job.total
      this.bar.value = job.done
    } else this.bar.removeAttribute('value')
    const count = job?.total ? `，${amount(job.done)} / ${amount(job.total)}` : ''
    this.told.textContent = this.running ? job.note + count : job?.error || ''
    this.told.classList.toggle('bad', !this.running && Boolean(job?.error))
    if (before && job?.state === 'done') this.finished?.()
  }
}

// ---- on the conversation page

let starter
/** Offer the download when there is no language model to talk to yet. */
function showStarter() {
  const missing = !setup.ready
  if (missing || starter) enable(!missing)
  if (missing) {
    $('online').textContent = '未安装模型'
    statusLine('对话模型未安装')
  }
  $('setup').hidden = !missing
  $('samples').hidden = missing
  if (!missing) return
  if (!starter) {
    const model = setup.suggested || 'qwen3:4b'
    const find = name => setup.models.find(one => one.name === name)
    const chosen = find(model)
    const parts = [chosen, find('bge-m3')].filter(one => !one.there)
    const engine = setup.engine ? 0 : setup.parts.find(part => part.id === 'engine').size
    const total = parts.reduce((sum, one) => sum + one.size, engine)
    starter = new DownloadRow('start', {name: chosen.title, note: model, size: total}, model)
    starter.finished = () => location.reload()
    $('setup-row').replaceChildren(starter.node)
    const card = setup.graphics
    $('setup-text').textContent = setup.suggested
      ? `检测到 ${card.name}（${Math.round(card.memory / 1024)} GB 显存），推荐${chosen.title}。所需组件会自动安装，下载完成后即可开始对话。`
      : '未检测到满足要求的 NVIDIA 显卡，本地模型响应较慢，推荐使用在线 API。'
  }
  starter.update({there: false})
}

let wantsOnline = false // the settings page opens with the online service
$('use-api').onclick = () => (wantsOnline = true)

// ---- on the settings page

function modelRows() {
  const box = el('div', {className: 'downloads'})
  const rows = new Map()
  const show = () => {
    if (!box.isConnected && rows.size) return setupViews.delete(show)
    const wanted = Object.keys(setup.jobs)
      .filter(id => id.startsWith('model:'))
      .map(id => ({name: id.slice(6), title: id.slice(6), size: 0, note: '', there: false}))
    const all = [...setup.models, ...wanted]
    for (const one of all) {
      if (!rows.has(one.name)) {
        const row = new DownloadRow('model:' + one.name, {...one, name: one.title})
        row.finished = async () => {
          state.values.model = (await api('settings')).values.model
          await listLocal()
          label(state.values.model)
        }
        rows.set(one.name, row)
        box.append(row.node)
      }
      const known = setup.models.find(other => other.name === one.name)
      rows.get(one.name).update(known || one)
    }
  }
  setupViews.add(show)
  return box
}
function partRows() {
  const box = el('div', {className: 'downloads'})
  const rows = new Map()
  const show = () => {
    if (!box.isConnected && rows.size) return setupViews.delete(show)
    for (const part of setup.parts) {
      if (!rows.has(part.id)) {
        const row = new DownloadRow('part:' + part.id, part)
        row.finished = () => note('安装完成，重启程序后生效', 'good')
        rows.set(part.id, row)
        box.append(row.node)
      }
      rows.get(part.id).update(part)
    }
  }
  setupViews.add(show)
  return box
}
