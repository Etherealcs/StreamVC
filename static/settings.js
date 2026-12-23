'use strict'
// The settings page. Values live on the server (voice_settings.py), except how the pages
// look, which is kept in this browser and takes effect at once.

const SERVICES = [
  ['https://api.deepseek.com', 'DeepSeek'],
  ['https://dashscope.aliyuncs.com/compatible-mode/v1', '阿里云百炼（通义千问）'],
  ['https://api.siliconflow.cn/v1', '硅基流动 SiliconFlow'],
  ['https://api.openai.com/v1', 'OpenAI'],
  ['http://127.0.0.1:8000/v1', '自托管（vLLM、LM Studio 等）'],
  ['', '自定义'],
]
const TABS = [
  ['model', '模型服务'],
  ['talk', '对话'],
  ['sound', '语音合成'],
  ['look', '界面'],
  ['used', '组件管理'],
]
const box = $('settings')
let state // as the server gave it: values, limits, locked, keys, models
let installed = {}

// ---- building blocks

function field(id, name, control, hint, button) {
  control.id = id
  const main = button ? el('div', {className: 'pair'}, control, button) : control
  const label = el('label', {htmlFor: id}, name)
  return el('div', {className: 'field'}, label, main, hint && el('small', {}, hint))
}
function toggle(id, name, hint) {
  const input = el('input', {type: 'checkbox', id})
  return el('label', {className: 'switch'}, el('b', {}, name), el('small', {}, hint), input)
}
function slider(id, name, hint, show, step) {
  const [min, max] = state.limits[id]
  const input = el('input', {type: 'range', min, max, step})
  const out = el('output')
  input.oninput = () => (out.textContent = show(+input.value))
  const made = field(id, name, input, hint)
  const row = el('div', {className: 'slide'})
  input.replaceWith(row)
  row.append(input, out)
  return made
}
const text = (props = {}) => el('input', {spellcheck: false, ...props})
const choice = pairs => el('select', {}, ...pairs.map(([value, name]) => new Option(name, value)))
const button = (id, name) => el('button', {type: 'button', id}, name)

const online = () => box.querySelector('[name=provider][value=api]').checked
const address = () => $('api_url').value.trim().replace(/\/+$/, '')

// ---- the panes

function modelPane() {
  const kind = (value, name, hint) => {
    const input = el('input', {type: 'radio', name: 'provider', value})
    return el('label', {}, input, el('b', {}, name), el('small', {}, hint))
  }
  const local = el(
    'div',
    {id: 'local'},
    field('model_pick', '对话模型', el('select'), '', button('refresh', '刷新列表')),
    el('h3', {}, '下载模型'),
    modelRows(),
    field(
      'other',
      '其他模型',
      text({placeholder: '例如 qwen3:8b'}),
      '输入 Ollama 模型库中的名称，需支持工具调用。可在 ollama.com/library 查询。',
      button('get', '下载'),
    ),
  )
  const remote = el(
    'div',
    {id: 'remote'},
    field('service', '服务商', choice(SERVICES)),
    field('api_url', 'Base URL', text({type: 'url', placeholder: 'https://api.example.com/v1'})),
    field(
      'key',
      'API Key',
      text({type: 'password', autocomplete: 'off'}),
      '仅保存在本机，且只用于上述地址。',
      button('forget', '删除'),
    ),
    field('api_model', '模型', text({list: 'names'}), '', button('list', '获取列表')),
    el('datalist', {id: 'names'}),
    toggle('api_fallback', '故障切换', '在线服务不可用时自动切换到本地模型，30 秒后重试。'),
    el(
      'p',
      {className: 'about', style: 'margin-top:18px'},
      '对话文本、近期上下文和相关日程将发送至该服务商，音频始终在本机处理。',
    ),
  )
  const more = el(
    'details',
    {},
    el('summary', {}, '高级参数'),
    slider('llm_temperature', 'Temperature', '', value => value.toFixed(2), 0.05),
    slider('llm_max_tokens', '最大输出长度（tokens）', '', value => value, 10),
    field(
      'helper_model',
      '断句判断模型',
      text({placeholder: '默认使用本地对话模型', list: 'locals'}),
      '仅支持本地模型。使用在线 API 时推荐 qwen2.5:1.5b，可节省约 4 GB 显存。',
    ),
    field(
      'embed_model',
      'Embedding 模型',
      text({list: 'locals'}),
      '用于语义打断，仅支持本地模型。',
    ),
    field(
      'api_extra',
      '附加请求参数',
      text({placeholder: '{"top_p": 0.8}'}),
      'JSON 格式，合并到在线 API 的请求体。',
    ),
    el('datalist', {id: 'locals'}),
  )
  return [
    el(
      'div',
      {className: 'kinds'},
      kind('ollama', '本地模型', '通过 Ollama 在本机推理'),
      kind('api', '在线 API', '兼容 OpenAI Chat Completions'),
    ),
    local,
    remote,
    button('try', '测试连接'),
    el('p', {className: 'result', id: 'result', role: 'status'}),
    more,
  ]
}
const PANES = {
  model: modelPane,
  talk: () => [
    field(
      'persona',
      '自定义指令',
      el('textarea', {maxLength: 200, placeholder: '例如：称呼我为船长，回答尽量简短'}),
      '控制回答的语气和风格，最多 200 字。',
    ),
    toggle('turn_detect', '语义断句', '结合文本和语调判断发言是否结束。关闭后使用固定静音时长。'),
    slider(
      'turn_hold',
      '最长等待时间',
      '发言未结束时继续等待的上限。',
      v => `${v.toFixed(1)} 秒`,
      0.1,
    ),
    toggle('semantic_intent', '语义打断', '区分附和与打断意图。关闭后使用关键词规则。'),
    toggle('speculate', '预生成', '在发言停顿时提前推理以降低延迟，会增加 token 用量。'),
    toggle('remind', '日程提醒', '日程开始时语音播报，需保持页面打开。'),
  ],
  sound: () => [
    toggle(
      'expressive',
      '情感语音',
      'Qwen3-TTS，支持六种语气，约占用 3.5 GB 显存。关闭后使用 VITS。',
    ),
    slider(
      'expressive_keep_alive',
      '模型驻留时间',
      '所有会话关闭后，延迟多久释放显存。',
      value => (value < 60 ? `${value} 秒` : `${Math.round(value / 6) / 10} 分钟`),
      10,
    ),
    field(
      'command',
      '创建音色',
      text({readOnly: true, value: 'voice --new boss 冷峻老板 "三十岁男性，嗓音低沉冷峻"'}),
      '在项目目录的终端运行 voice.sh 或 voice.bat，根据文字描述生成新音色，约需 2 分钟。',
    ),
  ],
  look: () => [
    field(
      'theme_pick',
      '主题',
      choice([
        ['auto', '跟随系统'],
        ['light', '浅色'],
        ['dark', '深色'],
      ]),
    ),
    field(
      'transport',
      '音频传输',
      choice([
        ['ws', 'WebSocket'],
        ['rtc', 'WebRTC'],
      ]),
      '切换后重新加载页面。',
    ),
    el('div', {id: 'showrow'}, toggle('show', '3D 角色', '关闭后不渲染角色，可降低显卡占用。')),
    el(
      'p',
      {className: 'about', style: 'margin-top:26px'},
      '退出程序将停止服务并释放显存。再次使用时运行启动脚本。',
    ),
    button('quit', '退出程序'),
  ],
  used: () => {
    const head = ['功能', '模型', '状态'].map(name => el('th', {}, name))
    const rows = state.models.map(one => {
      const name = el('td', {}, one.name, one.note && el('small', {}, one.note))
      const ok = el('td', {className: one.ok ? 'yes' : 'no'}, one.ok ? '正常' : '未安装')
      return el('tr', {}, el('td', {}, one.job), name, ok)
    })
    return [
      el('h3', {}, '安装与下载'),
      partRows(),
      el('h3', {}, '正在使用的模型'),
      el('table', {}, el('thead', {}, el('tr', {}, ...head)), el('tbody', {}, ...rows)),
    ]
  },
}

// ---- what is in the form

function value(input) {
  if (input.type === 'checkbox') return input.checked
  return input.type === 'range' ? +input.value : input.value.trim()
}
function changes() {
  const now = {
    provider: online() ? 'api' : 'ollama',
    model: $('model_pick').value || state.values.model,
  }
  for (const name of Object.keys(state.values)) {
    const input = $(name)
    if (!(name in now) && box.contains(input)) now[name] = value(input)
  }
  return Object.fromEntries(Object.entries(now).filter(([name, x]) => x !== state.values[name]))
}
/** Show what belongs to the chosen service. */
function follow() {
  $('local').hidden = online()
  $('remote').hidden = !online()
  const known = SERVICES.find(([url]) => url === address())
  const saved = state.keys.includes(address())
  $('service').value = known ? known[0] : ''
  $('key').placeholder = saved ? '已保存，留空则不修改' : '自托管服务可留空'
  $('forget').hidden = !saved
}
function note(words, kind = '') {
  const line = box.querySelector('.foot p')
  line.textContent = words
  line.className = kind
}
function result(words, kind = '') {
  $('result').textContent = words
  $('result').className = 'result ' + kind
}
async function listLocal() {
  installed = await api('models').catch(() => ({}))
  const names = Object.keys(installed)
  const chat = names.filter(name => !installed[name].embedding)
  const now = state.values.model.replace(/:latest$/, '')
  if (!chat.includes(now)) chat.unshift(now)
  const size = name =>
    installed[name] ? `${(installed[name].size / 1e9).toFixed(1)} GB` : '未安装'
  $('model_pick').replaceChildren(...chat.map(name => new Option(`${name}（${size(name)}）`, name)))
  $('model_pick').value = now
  state.values.model = now
  $('locals').replaceChildren(...names.map(name => new Option(name)))
}
function service() {
  return {
    provider: online() ? 'api' : 'ollama',
    url: $('api_url').value,
    key: $('key').value,
    extra: $('api_extra').value,
    model: online() ? $('api_model').value.trim() : $('model_pick').value,
  }
}

// ---- actions

/** Run a job behind a button; a failure is shown below the model. */
function on(id, job) {
  $(id).onclick = async () => {
    $(id).disabled = true
    try {
      await job()
    } catch (error) {
      result(error.message, 'bad')
    } finally {
      $(id).disabled = false
    }
  }
}
async function save() {
  const changed = changes()
  const key = $('key').value.trim()
  if (!key && !Object.keys(changed).length) return note('没有需要保存的更改')
  $('save').disabled = true
  note('正在保存…')
  try {
    const got = await api('settings', {changes: changed, ...(key ? {key} : {})})
    state = got
    $('key').value = ''
    follow()
    label(got.label)
    if (got.note) return note(`已保存。${got.note}`, 'bad')
    tip('')
    note('已保存', 'good')
    follows().catch(() => {}) // a model may be there now
    if (Object.keys(changed).some(name => got.reload.includes(name))) location.reload()
  } catch (error) {
    note(error.message, 'bad')
  } finally {
    $('save').disabled = false
  }
}
function wire() {
  for (const radio of box.querySelectorAll('[name=provider]')) {
    radio.checked = radio.value === state.values.provider
    radio.disabled = state.locked.includes('provider')
    radio.onchange = () => {
      result('')
      follow()
    }
  }
  for (const [name, now] of Object.entries(state.values)) {
    const input = name === 'model' ? $('model_pick') : $(name)
    if (!input || !box.contains(input)) continue
    if (input.type === 'checkbox') input.checked = now
    else input.value = now
    input.oninput?.()
    input.disabled = state.locked.includes(name)
    if (input.disabled) input.title = '由环境变量指定'
  }
  $('api_url').oninput = follow
  $('service').onchange = () => {
    $('api_url').value = $('service').value
    $('api_model').value = ''
    $('names').replaceChildren()
    result('')
    follow()
    if (!$('service').value) $('api_url').focus()
  }
  on('refresh', async () => {
    await listLocal()
    if (!Object.keys(installed).length) throw Error('无法连接本地 Ollama 服务')
    result('')
  })
  on('list', async () => {
    const names = await api('models', service())
    $('names').replaceChildren(...names.map(name => new Option(name)))
    result(names.length ? `已获取 ${names.length} 个模型` : '接口未返回模型')
    $('api_model').focus()
  })
  on('try', async () => {
    result('正在测试…')
    const got = await api('models/test', service())
    const tools = got.tools ? '工具调用正常' : '工具调用异常，日程功能不可用'
    result(
      `首 Token ${got.first} ms，${tools}。回答：${got.text || '（空）'}`,
      got.tools ? 'good' : 'bad',
    )
  })
  on('forget', async () => {
    if (address() !== state.values.api_url) throw Error('请先保存当前地址')
    state = await api('settings', {changes: {}, key: ''})
    $('key').value = ''
    follow()
    result('API Key 已删除')
  })
  $('theme_pick').value = theme.choice
  $('theme_pick').onchange = () => theme.set($('theme_pick').value)
  $('showrow').hidden = !roles.length
  $('show').checked = shown()
  $('show').onchange = () => showStage($('show').checked)
  $('transport').value = useRtc ? 'rtc' : 'ws'
  $('transport').onchange = () => {
    location.search = $('transport').value === 'rtc' ? '?transport=rtc' : ''
  }
  $('save').onclick = save
  $('get').onclick = () => {
    const name = $('other').value.trim()
    if (name) download('model:' + name)
  }
  $('quit').onclick = async () => {
    $('quit').disabled = true
    await api('quit', {}).catch(() => {})
    note('服务已停止，可以关闭此窗口。')
  }
}
function tab(name) {
  for (const one of box.querySelectorAll('.tabs button')) {
    one.setAttribute('aria-selected', one.dataset.tab === name)
  }
  for (const pane of box.querySelectorAll('.pane')) pane.hidden = pane.dataset.tab !== name
  box.querySelector('.panes').scrollTop = 0
  note('')
}
/** Called when the page is shown. */
async function openSettings() {
  try {
    state = await api('settings')
    await follows()
  } catch (error) {
    return tip(error.message)
  }
  const tabs = TABS.map(([id, name]) => {
    const made = el('button', {type: 'button', role: 'tab', onclick: () => tab(id)}, name)
    made.dataset.tab = id
    return made
  })
  const panes = TABS.map(([id]) => {
    const pane = el('div', {className: 'pane', role: 'tabpanel'}, ...PANES[id]())
    pane.dataset.tab = id
    return pane
  })
  box.replaceChildren(
    el('div', {className: 'tabs', role: 'tablist'}, ...tabs),
    el('div', {className: 'panes'}, ...panes),
    el(
      'div',
      {className: 'foot'},
      el('button', {type: 'button', className: 'strong', id: 'save'}, '保存'),
      el('p', {role: 'status'}),
    ),
  )
  wire()
  if (wantsOnline) box.querySelector('[name=provider][value=api]').checked = true
  wantsOnline = false
  follow()
  tab(TABS[0][0])
  for (const show of setupViews) show()
  await listLocal()
}
if (location.hash === '#settings') openSettings()
