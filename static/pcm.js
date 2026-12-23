class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.pcm = new Int16Array(512)
    this.index = 0
  }
  process(inputs) {
    const frame = inputs[0][0]
    if (frame)
      for (const v of frame) {
        this.pcm[this.index++] = Math.max(-1, Math.min(1, v)) * 32767
        if (this.index === 512) {
          this.port.postMessage(this.pcm.buffer, [this.pcm.buffer])
          this.pcm = new Int16Array(512)
          this.index = 0
        }
      }
    return true
  }
}
registerProcessor('capture', Capture)
