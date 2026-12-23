// Makes further characters out of the sample models: other hair, clothes and eyes, glasses,
// a beard. Done when a model is loaded, so no changed model file has to be passed on. What a
// character wears is described in voice_avatars.py (``look``).
import * as THREE from 'three'

const luminance = (r, g, b) => (0.3 * r + 0.59 * g + 0.11 * b) / 255
const channels = hex => {
  const c = new THREE.Color(hex).convertLinearToSRGB()
  return [c.r * 255, c.g * 255, c.b * 255]
}

function materials(vrm, pattern) {
  const found = new Set()
  vrm.scene.traverse(o => {
    for (const m of [o.material].flat()) if (m && pattern.test(m.name)) found.add(m)
  })
  return found
}
function repaint(material, change) {
  // draw the texture again through ``change(pixels,w,h)``
  const old = material.map,
    image = old?.image
  if (!image) return
  const c = document.createElement('canvas')
  c.width = image.width
  c.height = image.height
  const g = c.getContext('2d', {willReadFrequently: true})
  g.drawImage(image, 0, 0)
  const data = g.getImageData(0, 0, c.width, c.height)
  change(data.data, c.width, c.height, g)
  g.putImageData(data, 0, 0)
  const made = new THREE.CanvasTexture(c)
  for (const k of ['colorSpace', 'flipY', 'wrapS', 'wrapT', 'magFilter', 'minFilter', 'channel'])
    made[k] = old[k]
  made.offset.copy(old.offset)
  made.repeat.copy(old.repeat)
  material.map = made
  if (material.shadeMultiplyTexture) material.shadeMultiplyTexture = made
  material.needsUpdate = true
}
function colour(vrm, pattern, hex, shade = 0.72) {
  // for textures painted in grey
  for (const m of materials(vrm, pattern)) {
    m.color?.set(hex)
    m.shadeColorFactor?.set(hex).multiplyScalar(shade)
    if (m.emissiveMap || m.emissive) m.emissive?.set(hex).multiplyScalar(0.5) // the shine of hair
  }
}
function dye(vrm, pattern, hex, {from = 0, to = 1, below = 1, depth = 0.55} = {}) {
  // For textures painted in colour: keep light and dark, replace the hue. Only pixels no
  // brighter than ``below`` change, which leaves a white shirt under a dark vest alone.
  const [r, g, b] = channels(hex)
  for (const m of materials(vrm, pattern)) {
    m.color?.set('#fff')
    m.shadeColorFactor?.set('#cfc8d2')
    repaint(m, p => {
      for (let i = 0; i < p.length; i += 4) {
        const l = luminance(p[i], p[i + 1], p[i + 2])
        if (l > below) continue
        const blue = below < 1 && p[i + 2] > p[i] * 1.6 && l > 0.25 // the shaded part of the shirt
        if (blue) continue
        const k = 1 - depth + depth * Math.min(1, Math.max(0, (l - from) / (to - from)))
        p[i] = r * k
        p[i + 1] = g * k
        p[i + 2] = b * k
      }
    })
  }
}
function stubble(vrm, hex, strength = 0.26) {
  // the face texture shows the face from the front
  const [r, g, b] = channels(hex)
  for (const m of materials(vrm, /Face_00_SKIN/))
    repaint(m, (p, w, h) => {
      let seed = 7
      const noise = () => (seed = (seed * 16807) % 2147483647) / 2147483647
      for (let y = Math.round(h * 0.66); y < h * 0.96; y++)
        for (let x = Math.round(w * 0.14); x < w * 0.86; x++) {
          const u = Math.abs(x / w - 0.5),
            v = y / h
          const jaw = Math.min(1, Math.max(0, (v - (0.8 - u * 0.42)) / 0.07)) // chin, rising towards the ears
          const mouth =
            1 - Math.max(0, 1 - ((v - 0.765) / 0.03) ** 2) * Math.max(0, 1 - (u / 0.115) ** 4)
          const k = jaw * mouth * strength * (0.72 + 0.56 * noise())
          if (k <= 0) continue
          const i = (y * w + x) * 4
          p[i] += (r - p[i]) * k
          p[i + 1] += (g - p[i + 1]) * k
          p[i + 2] += (b - p[i + 2]) * k
        }
    })
}
function lines(vrm, hex = '#c98f78') {
  // of age: under the eyes and beside the nose
  for (const m of materials(vrm, /Face_00_SKIN/))
    repaint(m, (p, w, h, g) => {
      const c = document.createElement('canvas')
      c.width = w
      c.height = h
      const d = c.getContext('2d')
      d.strokeStyle = hex
      d.lineCap = 'round'
      d.lineWidth = w * 0.0042
      for (const s of [-1, 1]) {
        const X = u => w * (0.5 + s * u),
          Y = v => h * v
        d.globalAlpha = 0.75
        d.beginPath()
        d.moveTo(X(0.072), Y(0.665))
        d.quadraticCurveTo(X(0.115), Y(0.69), X(0.122), Y(0.735))
        d.stroke()
        d.globalAlpha = 0.6
        d.beginPath()
        d.moveTo(X(0.105), Y(0.598))
        d.quadraticCurveTo(X(0.155), Y(0.622), X(0.215), Y(0.6))
        d.stroke()
        for (const v of [0.385, 0.415]) {
          d.globalAlpha = 0.4
          d.beginPath()
          d.moveTo(X(0), Y(v + 0.004))
          d.quadraticCurveTo(X(0.07), Y(v - 0.006), X(0.13), Y(v + 0.006))
          d.stroke()
        }
      }
      const o = d.getImageData(0, 0, w, h).data
      for (let i = 0; i < p.length; i += 4) {
        const a = o[i + 3] / 255
        if (a) for (let k = 0; k < 3; k++) p[i + k] += (o[i + k] - p[i + k]) * a
      }
    })
}

// ---- things that are worn; placed by the drawn eyes, as the eye bones sit closer together
function face(vrm) {
  vrm.scene.updateMatrixWorld(true)
  const eyes = [new THREE.Box3(), new THREE.Box3()],
    skin = [],
    p = new THREE.Vector3()
  vrm.scene.traverse(o => {
    if (!o.isMesh) return
    const pos = o.geometry.attributes.position,
      all = [o.material].flat(),
      groups = o.geometry.groups.length
        ? o.geometry.groups
        : [{start: 0, count: Infinity, materialIndex: 0}]
    for (const g of groups) {
      const name = all[g.materialIndex]?.name || '',
        iris = /EyeIris/.test(name)
      if (!iris && !/Face_00_SKIN/.test(name)) continue
      const index = o.geometry.index,
        end = Math.min(g.start + g.count, index ? index.count : pos.count),
        seen = new Set()
      for (let k = g.start; k < end; k++) {
        const i = index ? index.getX(k) : k
        if (seen.has(i)) continue
        seen.add(i)
        o.getVertexPosition(i, p)
        o.localToWorld(p)
        if (iris) eyes[p.x > 0 ? 1 : 0].expandByPoint(p)
        else skin.push(p.clone())
      }
    }
  })
  const [a, b] = eyes.map(e => e.getCenter(new THREE.Vector3())),
    middle = a.clone().add(b).multiplyScalar(0.5),
    apart = b.x - a.x
  const front = (x, y, r = 0.12) => {
    // how far the skin reaches out there
    let z = -Infinity
    for (const v of skin)
      if (Math.abs(v.x - x) < r * apart && Math.abs(v.y - y) < r * apart) z = Math.max(z, v.z)
    return Number.isFinite(z) ? z : middle.z
  }
  return {head: vrm.humanoid.getRawBoneNode('head'), middle, apart, front}
}
function wear(head, group) {
  // keep the place it has now, and follow the head
  group.updateMatrixWorld(true)
  head.attach(group)
  group.traverse(o => {
    o.frustumCulled = false
  })
}
const paint = (hex, shade) =>
  new THREE.MeshToonMaterial({
    color: hex,
    emissive: shade || hex,
    emissiveIntensity: shade ? 0.35 : 0.18,
  })

function glasses(vrm, {frame = '#2b2730', round = false} = {}) {
  const {head, middle, apart, front} = face(vrm),
    g = new THREE.Group(),
    m = paint(frame),
    thick = apart * 0.017
  const half = apart * 0.5,
    w = apart * (round ? 0.37 : 0.41),
    h = round ? w : apart * 0.27,
    y = middle.y - apart * 0.03
  const z = Math.max(front(middle.x, y), front(middle.x + half, y)) + apart * 0.05
  for (const s of [-1, 1]) {
    const outline = new THREE.Shape(),
      bend = x => -(Math.max(0, (x * s) / w + 0.2) ** 2) * apart * 0.07
    if (round) outline.absellipse(0, 0, w, h, 0, Math.PI * 2)
    else {
      const r = h * 0.6,
        q = h * 0.38
      outline.moveTo(-w + r, -h)
      outline.lineTo(w - r, -h)
      outline.quadraticCurveTo(w, -h, w, -h + r)
      outline.lineTo(w, h - q)
      outline.quadraticCurveTo(w, h, w - q, h)
      outline.lineTo(-w + q, h)
      outline.quadraticCurveTo(-w, h, -w, h - q)
      outline.lineTo(-w, -h + r)
      outline.quadraticCurveTo(-w, -h, -w + r, -h)
    }
    const path = new THREE.CatmullRomCurve3(
      outline
        .getSpacedPoints(48)
        .slice(0, -1)
        .map(p => new THREE.Vector3(p.x, p.y, bend(p.x))),
      true,
    )
    const rim = new THREE.Mesh(new THREE.TubeGeometry(path, 96, thick, 8, true), m)
    rim.position.set(middle.x + s * half, y, z)
    const pane = new THREE.Mesh(
      new THREE.ShapeGeometry(outline, 24),
      new THREE.MeshBasicMaterial({
        color: '#eef4ff',
        transparent: true,
        opacity: 0.08,
        depthWrite: false,
      }),
    )
    pane.position.copy(rim.position)
    const hinge = new THREE.Vector3(middle.x + s * (half + w), y + h * 0.35, z + bend(s * w)),
      ear = new THREE.Vector3(
        middle.x + s * (half + w + apart * 0.12),
        y + h * 0.5,
        z - apart * 1.35,
      )
    g.add(
      rim,
      pane,
      new THREE.Mesh(
        new THREE.TubeGeometry(new THREE.LineCurve3(hinge, ear), 4, thick * 0.9, 6),
        m,
      ),
    )
  }
  const gap = half - w
  g.add(
    new THREE.Mesh(
      new THREE.TubeGeometry(
        new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(middle.x - gap, y + h * 0.3, z),
          new THREE.Vector3(middle.x, y + h * 0.6, z + apart * 0.03),
          new THREE.Vector3(middle.x + gap, y + h * 0.3, z),
        ),
        12,
        thick,
        6,
      ),
      m,
    ),
  )
  wear(head, g)
}
function solid(points, depth, material) {
  // a rounded shape, mirrored about the middle
  const s = new THREE.Shape()
  s.moveTo(...points[0])
  for (let i = 1; i < points.length; i += 2) s.quadraticCurveTo(...points[i], ...points[i + 1])
  const all = s.getPoints(14),
    both = new THREE.Shape([
      ...all,
      ...all
        .slice(1, -1)
        .reverse()
        .map(p => new THREE.Vector2(-p.x, p.y)),
    ])
  const geo = new THREE.ExtrudeGeometry(both, {
    depth,
    bevelEnabled: true,
    bevelSize: depth * 0.55,
    bevelThickness: depth * 0.55,
    bevelSegments: 4,
    curveSegments: 14,
  })
  return new THREE.Mesh(geo, material)
}
function moustache(vrm, hex) {
  // and a pointed beard, which goes down with the jaw
  const {head, middle, apart: a, front} = face(vrm),
    m = paint(hex, '#8d8894'),
    upper = new THREE.Group(),
    lower = new THREE.Group()
  const lip = solid(
    [
      [0, 0.035 * a],
      [0.12 * a, 0.085 * a],
      [0.27 * a, 0.0 * a],
      [0.38 * a, -0.07 * a],
      [0.5 * a, -0.03 * a],
      [0.4 * a, -0.17 * a],
      [0.24 * a, -0.12 * a],
      [0.1 * a, -0.075 * a],
      [0, -0.045 * a],
    ],
    0.045 * a,
    m,
  )
  lip.position.set(middle.x, middle.y - 0.66 * a, front(middle.x, middle.y - 0.7 * a) - 0.02 * a)
  upper.add(lip)
  const beard = solid(
    [
      [0, 0.0 * a],
      [0.12 * a, 0.03 * a],
      [0.23 * a, -0.02 * a],
      [0.3 * a, -0.22 * a],
      [0.15 * a, -0.42 * a],
      [0.05 * a, -0.6 * a],
      [0, -0.62 * a],
    ],
    0.1 * a,
    m,
  )
  beard.position.set(middle.x, middle.y - 0.99 * a, front(middle.x, middle.y - 1.1 * a) - 0.09 * a)
  beard.rotation.x = -0.16
  lower.add(beard)
  wear(head, upper)
  wear(head, lower)
  vrm.scene.userData.jaw = {group: lower, rest: lower.position.y, drop: 0.11 * a}
}

export function dress(vrm, look) {
  if (!look) return
  if (look.hair) {
    look.dye
      ? dye(vrm, /HAIR/, look.hair, {from: 0.05, to: 0.17, depth: 0.3})
      : colour(vrm, /HAIR/, look.hair, look.hairShade)
  }
  if (look.brow) colour(vrm, /FaceBrow/, look.brow, 0.9)
  if (look.lash) colour(vrm, /FaceEye(lash|line)/, look.lash, 0.9)
  if (look.eyes) dye(vrm, /EyeIris/, look.eyes, {from: 0.1, to: 0.75, depth: 0.75})
  if (look.top)
    dye(vrm, /Tops/, look.top, {
      from: look.below ? 0.1 : 0.3,
      to: look.below ? 0.34 : 1,
      below: look.below || 1,
      depth: 0.5,
    })
  if (look.tie) dye(vrm, /AccessoryNeck/, look.tie, {from: 0.2, to: 0.7})
  if (look.stubble) stubble(vrm, look.stubble)
  if (look.lines) lines(vrm)
  if (look.glasses) glasses(vrm, look.glasses)
  if (look.beard) moustache(vrm, look.beard)
}
