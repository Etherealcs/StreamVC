// The character on the stage: loads a VRM model, moves the mouth in time with the audio
// that is heard, and reacts to the state of the conversation. Knows nothing about the
// transport; assistant.js drives it through window.avatar.
import * as THREE from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {VRMLoaderPlugin, VRMUtils} from '@pixiv/three-vrm'
import {dress} from './looks.js'

const SHAPES = ['aa', 'ih', 'ou', 'ee', 'oh']
const LEAD = 0.045 // lips move slightly before the sound they make
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
const damp = (from, to, tau, dt) => to + (from - to) * Math.exp(-dt / tau)
const rand = (a, b) => a + Math.random() * (b - a)
// Slow, never repeating drift, about -1..1.
const drift = (t, seed) =>
  (Math.sin(t * 0.61 + seed) +
    Math.sin(t * 1.07 + seed * 2.3) * 0.6 +
    Math.sin(t * 0.23 + seed * 0.7) * 0.8) /
  2.4

// Head yaw/pitch/roll and lean in radians, gaze offset in metres beside the camera.
const MOODS = {
  idle: {yaw: 0, pitch: 0, roll: 0, lean: 0, x: 0, y: 0, smile: 0.12},
  listen: {yaw: 0, pitch: 0.05, roll: 0.07, lean: 0.05, x: 0, y: 0, smile: 0.1},
  think: {yaw: 0.16, pitch: -0.1, roll: -0.05, lean: -0.02, x: 0.75, y: 0.5, smile: 0},
  speak: {yaw: 0, pitch: 0.01, roll: 0, lean: 0.02, x: 0, y: 0, smile: 0.16},
  attend: {yaw: 0, pitch: 0.03, roll: 0.09, lean: 0.06, x: 0, y: 0, smile: 0.05},
}

// The face that goes with how a sentence is said (voice_moods.py). Kept well below full
// weight: these models close the eyes for a full "happy" and the mouth has to stay free.
const FACES = {
  calm: {},
  gentle: {relaxed: 0.5},
  happy: {relaxed: 0.75, happy: 0.12},
  excited: {relaxed: 0.55, happy: 0.25, surprised: 0.3},
  serious: {angry: 0.1},
  sorry: {sad: 0.45},
}
const FACE = ['relaxed', 'happy', 'surprised', 'angry', 'sad']

class Stage {
  constructor(canvas) {
    this.canvas = canvas
    this.renderer = new THREE.WebGLRenderer({canvas, antialias: true, powerPreference: 'low-power'})
    this.scene = new THREE.Scene()
    const key = new THREE.DirectionalLight(0xffffff, 2.05)
    key.position.set(0.7, 1.3, 1.6)
    this.scene.add(key, new THREE.AmbientLight(0xffffff, 0.75))
    this.camera = new THREE.PerspectiveCamera(22, 1, 0.1, 20)
    this.gaze = new THREE.Object3D()
    this.scene.add(this.gaze)
    this.loader = new GLTFLoader()
    this.loader.register(parser => new VRMLoaderPlugin(parser))
    this.clock = () => performance.now() / 1000
    this.queue = []
    this.weights = [0, 0, 0, 0, 0]
    this.open = 0
    this.base = 'idle'
    this.attending = false
    this.nods = []
    this.startle = 0
    this.face = FACE.map(() => 0)
    this.smile = 1
    this.pose = {...MOODS.idle}
    this.blinkAt = 2
    this.blinkFrom = -1
    this.glance = {x: 0, y: 0, until: 0}
    this.nextNod = 0
    this.spare = 0
    this.last = performance.now() / 1000
    this.visible = true
    this.frames = 0
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement)
    requestAnimationFrame(() => this.loop())
  }
  resize() {
    const {clientWidth: w, clientHeight: h} = this.canvas.parentElement
    if (!w || !h) return
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5))
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w / h
    this.frame()
  }
  frame() {
    if (!this.vrm) return
    // Head and shoulders, whatever the height of the model or the shape of the panel.
    const head = this.head,
      size = this.size,
      narrow = Math.max(1, 0.78 / this.camera.aspect)
    this.home = new THREE.Vector3(0, head - size * 0.33, size * 8.8 * narrow)
    this.camera.position.copy(this.home)
    this.camera.lookAt(0, head - size * 0.55, 0)
    this.camera.updateProjectionMatrix()
  }
  async show(role) {
    const wanted = (this.wanted = role.id)
    this.hush(true)
    const gltf = await this.loader.loadAsync(role.model)
    const vrm = gltf.userData.vrm
    if (this.wanted !== wanted) {
      VRMUtils.deepDispose(vrm.scene)
      return false
    }
    VRMUtils.removeUnnecessaryVertices(gltf.scene)
    VRMUtils.combineSkeletons(gltf.scene)
    VRMUtils.rotateVRM0(vrm)
    vrm.scene.traverse(o => {
      o.frustumCulled = false
    })
    dress(vrm, role.look)
    this.smile = role.smile ?? 1
    this.jaw = vrm.scene.userData.jaw // a beard, which goes down when the mouth opens
    if (this.vrm) {
      this.scene.remove(this.vrm.scene)
      VRMUtils.deepDispose(this.vrm.scene)
    }
    this.vrm = vrm
    this.scene.add(vrm.scene)
    this.backdrop(role.tint)
    // Version 0 models face the other way, which mirrors rotations about x and z.
    this.side = vrm.meta.metaVersion === '0' ? -1 : 1
    vrm.lookAt.target = this.gaze
    for (const name of SHAPES)
      for (const bind of vrm.expressionManager.getExpression(name)?.binds ?? [])
        if ('weight' in bind) bind.weight *= role.mouth
    this.rest()
    vrm.update(0)
    vrm.scene.updateMatrixWorld(true)
    const at = name => vrm.humanoid.getRawBoneNode(name).getWorldPosition(new THREE.Vector3()).y
    this.head = at('head') + (at('head') - at('neck')) * 0.9
    this.size = Math.max(0.16, (at('head') - at('neck')) * 2.1)
    this.frame()
    for (let i = 0; i < 30; i++) this.step(1 / 30) // let hair and cloth settle before the first picture
    this.renderer.render(this.scene, this.camera)
    return true
  }
  backdrop(tint) {
    // Painted into the scene: soft hair edges get dark fringes on a see-through canvas.
    this.scene.background = new THREE.Color(tint)
  }
  bone(name) {
    return this.vrm.humanoid.getNormalizedBoneNode(name)
  }
  rest() {
    const s = this.side
    this.arms = {left: -1.27 * s, right: 1.27 * s}
    this.bone('leftUpperArm').rotation.z = this.arms.left
    this.bone('rightUpperArm').rotation.z = this.arms.right
    this.bone('leftLowerArm').rotation.z = -0.12 * s
    this.bone('rightLowerArm').rotation.z = 0.12 * s
  }
  // ---- what the conversation tells the character
  say(mouth, start, length, tone) {
    // events in ms from ``start`` seconds on this.clock
    if (mouth?.length) this.queue.push({mouth, start, end: start + length, tone})
    this.base = 'idle'
  }
  hush(quiet = false) {
    if (this.speaking && !quiet) {
      this.startle = 0.35
      this.mood('listen')
    }
    this.queue.length = 0
    this.attending = false
  }
  mood(name) {
    this.base = name
    this.since = this.time || 0
  }
  attend(value) {
    this.attending = value
  }
  yield() {
    this.spare = performance.now() / 1000 + 60
  } // sound ran dry: leave the GPU alone for a while
  nod() {
    const t = this.time || 0
    this.nods.push(t, t + 0.42)
  }
  get speaking() {
    const t = this.clock()
    return this.queue.some(clip => clip.start <= t + 0.15 && clip.end > t)
  }
  get state() {
    return this.attending && this.queue.length ? 'attend' : this.speaking ? 'speak' : this.base
  }
  // ---- one frame
  target() {
    const t = this.clock() + LEAD
    while (this.queue.length && this.queue[0].end + 0.1 < t) this.queue.shift()
    let clip // the latest one begun: short pieces of one sentence follow without a gap
    for (const c of this.queue) if (c.start <= t) clip = c
    this.tone = clip?.tone
    if (!clip || clip.end <= t) return null
    const ms = (t - clip.start) * 1000
    let now = clip.mouth[0]
    for (const event of clip.mouth) {
      if (event[0] > ms) break
      now = event
    }
    return now
  }
  moveMouth(dt) {
    const event = this.target(),
      scale = this.attending ? 0.55 : 1
    let open = 0
    for (let i = 0; i < 5; i++) {
      const to = event ? (event[i + 1] / 100) * scale : 0
      // Closing for m/b/p, or because the voice was cut, has to be quick to be seen.
      const tau = !event ? 0.02 : to < this.weights[i] ? 0.03 : 0.038
      this.weights[i] = damp(this.weights[i], to, tau, dt)
      if (this.weights[i] < 0.004) this.weights[i] = 0
      open = Math.max(open, this.weights[i])
      this.vrm.expressionManager.setValue(SHAPES[i], this.weights[i])
    }
    this.open = open
    if (this.jaw) this.jaw.group.position.y = this.jaw.rest - this.jaw.drop * open
  }
  blink(t) {
    if (t > this.blinkAt) {
      this.blinkFrom = t
      this.blinkAt = t + (Math.random() < 0.15 ? 0.28 : rand(2, 5.5))
    }
    const p = (t - this.blinkFrom) / 0.16
    this.vrm.expressionManager.setValue('blink', p >= 0 && p <= 1 ? Math.sin(Math.PI * p) : 0)
  }
  step(dt) {
    const t = (this.time = (this.time || 0) + dt)
    if (this.base === 'listen' && t - this.since > 5) this.base = 'idle' // nothing more was said
    const state = this.state,
      goal = MOODS[state],
      p = this.pose,
      s = this.side
    for (const k in p)
      p[k] = damp(p[k], goal[k], state === 'attend' || this.startle > 0 ? 0.12 : 0.28, dt)
    this.moveMouth(dt)
    this.blink(t)
    this.energy = damp(this.energy || 0, this.open, 0.16, dt)
    if (state === 'listen' && t > this.nextNod) {
      if (this.nextNod) this.nods.push(t)
      this.nextNod = t + rand(2.6, 4.6)
    }
    if (state !== 'listen') this.nextNod = t + rand(1.4, 2.4)
    this.nods = this.nods.filter(at => t - at < 0.42)
    const nod = this.nods.reduce(
      (sum, at) => (t > at ? sum + Math.sin(((t - at) / 0.42) * Math.PI) * 0.15 : sum),
      0,
    )
    this.startle = Math.max(0, this.startle - dt)
    const sway = calm ? 0.25 : 1,
      lively = state === 'speak' ? 1.9 : 1
    const yaw = p.yaw + drift(t, 1) * 0.05 * sway * lively
    const pitch =
      p.pitch +
      drift(t, 5) * 0.022 * sway * lively +
      nod -
      this.energy * 0.045 +
      (this.startle > 0 ? -0.05 : 0)
    const roll = p.roll + drift(t, 9) * 0.03 * sway * lively
    const breath = Math.sin(t * 1.65)
    const set = (name, x, y, z) => this.bone(name)?.rotation.set(x * s, y, z * s)
    set('neck', pitch * 0.4, yaw * 0.4, roll * 0.4)
    set('head', pitch * 0.6, yaw * 0.6, roll * 0.6)
    set(
      'spine',
      p.lean * 0.5 + breath * 0.006,
      drift(t, 3) * 0.02 * sway,
      drift(t, 7) * 0.012 * sway,
    )
    set('chest', p.lean * 0.5 + breath * 0.012, yaw * 0.12, 0)
    this.bone('leftUpperArm').rotation.z = this.arms.left + breath * 0.008 * s
    this.bone('rightUpperArm').rotation.z = this.arms.right - breath * 0.008 * s
    if (t > this.glance.until) {
      const near = state === 'speak' || state === 'idle'
      this.glance = {
        x: near ? rand(-0.09, 0.09) : 0,
        y: near ? rand(-0.05, 0.05) : 0,
        until: t + rand(0.7, 2.6),
      }
    }
    if (this.home)
      this.gaze.position.set(p.x + this.glance.x, this.home.y + p.y + this.glance.y, this.home.z)
    const goalFace = FACES[this.tone] || {},
      show = this.vrm.expressionManager
    FACE.forEach((name, i) => {
      const to = Math.max(goalFace[name] || 0, i ? 0 : p.smile * this.smile)
      this.face[i] = damp(this.face[i], to, to > this.face[i] ? 0.16 : 0.5, dt) // fades more slowly than it comes
      show.setValue(name, this.face[i])
    })
    this.vrm.update(dt)
  }
  loop() {
    requestAnimationFrame(() => this.loop())
    const now = performance.now() / 1000,
      dt = now - this.last
    // The GPU is shared with the models. At 60 frames a second the expressive voice was
    // starved: five seconds to the first sound and long breaks. At 30 it keeps up.
    if (!this.vrm || !this.visible || dt < (now < this.spare ? 1 / 15.5 : 1 / 31)) return
    this.last = now
    this.step(Math.min(dt, 0.1))
    this.renderer.render(this.scene, this.camera)
    this.frames++
  }
}

try {
  window.avatar = new Stage(document.getElementById('figure'))
  window.dispatchEvent(new Event('avatar'))
} catch (error) {
  console.warn('avatar unavailable:', error) // no WebGL: the portrait stays, speech still works
  window.dispatchEvent(new CustomEvent('avatar', {detail: 'unavailable'}))
}
