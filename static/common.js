'use strict'
// What both pages need: short names for the DOM, the session token and the requests.
const $ = id => document.getElementById(id)

// The start script opens the page with the token behind the #. It is kept for this tab only.
if (/^#[\w-]{30,}$/.test(location.hash)) {
  sessionStorage.token = location.hash.slice(1)
  history.replaceState(null, '', location.pathname + location.search)
}
const token = sessionStorage.token || ''

/** A new element. Properties the element does not have become attributes. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag)
  for (const [name, value] of Object.entries(props)) {
    if (name in node && name !== 'list') node[name] = value
    else node.setAttribute(name, value)
  }
  node.append(...children.filter(child => child != null))
  return node
}

/** Ask the server. An object is sent as JSON, anything else (a file, a form) as it is. */
async function api(path, body) {
  const json = body?.constructor === Object
  const headers = {'x-session': token}
  if (json) headers['content-type'] = 'application/json'
  const reply = await fetch('/api/' + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers,
    body: json ? JSON.stringify(body) : body,
  })
  const data = await reply.json().catch(() => ({}))
  if (reply.ok) return data
  if (reply.status === 403) throw Error('会话已失效，请重新运行 ./启动.sh')
  throw Error(typeof data.detail === 'string' ? data.detail : '请求失败，请刷新页面重试')
}
