"""Headless Chrome check of the character: loading, lip sync, interruption, reactions.

Needs a running server. Samples the mouth and the sound once per frame while a real
answer plays, so the numbers describe what a viewer sees and hears.

    voice_avatar_test.py [url file] [folder for screenshots] [ws] [rtc] [spoken]
"""

import base64
import statistics
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from voice_mouth import from_audio

URL = Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text().strip()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
READY = "()=>window.avatar?.vrm&&!document.querySelector('.view').matches('.waiting')"
# Records the sound that is played, stamped with the audio clock, and per drawn frame the
# moment being heard, the five mouth weights, the state and the head pitch.
RECORD = """async()=>{
  unlock()
  const code=`registerProcessor('tap',class extends AudioWorkletProcessor{
    process(i){if(i[0][0])this.port.postMessage([currentFrame,i[0][0].slice()]);return true}})`
  await output.audioWorklet.addModule(URL.createObjectURL(new Blob([code],{type:'text/javascript'})))
  const source=useRtc?output.createMediaStreamSource(remote.srcObject):volume
  const tap=new AudioWorkletNode(output,'tap');source.connect(tap)
  window.heardAudio=[];tap.port.onmessage=e=>heardAudio.push(e.data)
  window.log=[];window.clips=[]
  const handle=onEvent
  onEvent=m=>{if(m.type==='audio')clips.push(m);handle(m)}
  const tick=()=>{
    const a=window.avatar,now=output.currentTime-(output.outputLatency||output.baseLatency||0)
    log.push([now,a.open,performance.now(),a.state,a.bone('head').rotation.x*a.side,...a.weights])
    requestAnimationFrame(tick)}
  tick()}"""
# The recorded audio as base64 PCM16 from the first to the last block, gaps filled.
TAKE = """()=>{
  const first=heardAudio[0][0],last=heardAudio.at(-1),pcm=new Int16Array(last[0]+128-first)
  for(const [at,x] of heardAudio)for(let i=0;i<x.length;i++)pcm[at-first+i]=Math.max(-1,Math.min(1,x[i]))*32767
  let s='';const u=new Uint8Array(pcm.buffer);for(let i=0;i<u.length;i+=8192)s+=String.fromCharCode(...u.subarray(i,i+8192))
  return [first/output.sampleRate,output.sampleRate,btoa(s)]}"""


def drawn_and_due(rows, take, clips):
    """Mouth weights every 10 ms: as drawn, and as they should be for the sound heard.

    Over WebSocket each clip is located in the recording by cross-correlation, so its
    real playing time is used, not the scheduled one. WebRTC sends no PCM to look for;
    there the shapes are estimated from the recording (voice_mouth.from_audio).
    """
    start, rate, pcm = take
    audio = np.frombuffer(base64.b64decode(pcm), "<i2").astype("float32") / 32768
    grid = np.arange(0, len(audio) / rate, 0.01)

    def series(events):
        events = np.array(events, "float32")
        return events[np.searchsorted(events[:, 0], grid * 1000, "right") - 1, 1:] / 100

    if "pcm" in clips[0]:
        waves = []
        for clip in clips:
            x = np.frombuffer(base64.b64decode(clip["pcm"]), "<i2").astype("float32")
            at = np.arange(0, len(x) / clip["rate"], 1 / rate)
            waves.append(np.interp(at, np.arange(len(x)) / clip["rate"], x))

        def find(x, low, high):
            """Where ``x`` starts in the recording and how well it fits there (up to 1)."""
            low = max(low, 0)
            part = audio[low : high + len(x)]
            size = 1 << int(np.ceil(np.log2(len(part) + len(x))))
            match = np.fft.irfft(np.fft.rfft(part, size) * np.fft.rfft(x, size).conj())
            power = np.cumsum(np.r_[0, np.pad(part, (0, len(x))) ** 2])
            power = power[len(x) :][: len(part)] - power[: len(part)]
            match = match[: len(part)] / np.sqrt(power + 1e-3 * len(x) / rate)
            best = int(np.argmax(match))
            return low + best, float(match[best] / np.sqrt(np.sum(x**2) + 1e-9))

        # The first pieces are short and may be near silence: place two seconds at once.
        opening = np.concatenate(waves)[: 2 * rate]
        (end, _), events = find(opening, 0, len(audio)), [[0, 0, 0, 0, 0, 0]]
        for clip, x in zip(clips, waves, strict=True):
            quiet = np.sqrt(np.mean(x**2)) < 300
            # Usually a clip follows the last one directly. Looking further at once would
            # confuse short pieces of the same vowel.
            found, fit = (
                (end, 1) if quiet else find(x, end - rate // 50, end + rate // 50)
            )
            if fit < 0.8:
                found, _ = find(x, end - rate // 50, end + 3 * rate)
            events += [[found / rate * 1000 + e[0], *e[1:]] for e in clip["mouth"]]
            end = found + len(x)
        due = series(sorted(events, key=lambda e: e[0]))
    else:
        due = series(from_audio(audio, rate))
        end = np.flatnonzero(np.abs(audio) > 0.02)[-1]
    seen = np.array([[r[0] - start, *r[5:]] for r in rows], "float32")
    seen = seen[np.r_[True, np.diff(seen[:, 0]) > 0]]
    drawn = np.stack([np.interp(grid, seen[:, 0], c) for c in seen[:, 1:].T], 1)
    return drawn, due, start + end / rate


def lag(drawn, due):
    """(ms the drawn mouth is ahead of the sound, correlation there, at +-300 ms)."""

    def match(shift):
        n = len(drawn) - abs(shift)
        a, b = (drawn[:n], due[shift:]) if shift >= 0 else (drawn[-shift:], due[:n])
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    scores = {k: match(k) for k in range(-30, 31)}
    best = max(scores, key=scores.get)
    return best * 10, scores[best], max(scores[-30], scores[30])


def launch(pw, clip="ok"):
    return pw.chromium.launch(
        channel="chrome",
        args=[
            "--mute-audio",
            "--use-angle=vulkan",
            "--enable-features=Vulkan",
            "--ignore-gpu-blocklist",
            "--autoplay-policy=no-user-gesture-required",
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-audio-capture={Path('evals/audio').resolve()}/{clip}.wav%noloop",
        ],
    )


def enter(browser, errors, transport="ws"):
    page = browser.new_page(viewport={"width": 1450, "height": 1020})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL.replace("#", f"?transport={transport}#"))
    page.wait_for_selector("#mic:enabled", timeout=60000)
    page.wait_for_function(READY, timeout=60000)
    page.wait_for_function(
        "()=>!$('model').textContent.includes('加载')", timeout=90000
    )
    return page


def choose(page, role):
    page.click("#swap")
    page.click(f"#cast button[data-id={role}]")
    page.wait_for_function(READY, timeout=60000)
    if page.evaluate("role.voice") != "vits":
        page.wait_for_function("()=>$('style').textContent===role.style", timeout=90000)


def ask(page, text):
    page.fill("#input", text)
    page.click("#send")


def sync(page, name, question):
    page.evaluate("()=>{log.length=0;heardAudio.length=0;clips.length=0}")
    ask(page, question)
    page.wait_for_function("()=>window.avatar.speaking", timeout=40000)
    page.wait_for_timeout(900)
    if OUT:
        page.screenshot(path=OUT / f"speaking-{name.replace('/', '-')}.png")
    page.wait_for_function("()=>!active&&!window.avatar.speaking", timeout=90000)
    page.wait_for_timeout(300)
    rows, take = page.evaluate("log"), page.evaluate(TAKE)
    clips = page.evaluate("clips")
    drawn, due, end = drawn_and_due(rows, take, clips)
    shift, r, off = lag(drawn, due)
    states = {row[3] for row in rows}
    # Without the PCM the end is only known from the loudness, which fades out early.
    rest = end + (0.15 if "pcm" in clips[0] else 0.5)
    late = max((row[1] for row in rows if row[0] > rest), default=0)
    frames = [b[2] - a[2] for a, b in zip(rows, rows[1:], strict=False)]
    print(
        f"{name:13s} {len(clips):2d} clips  mouth ahead of sound {shift:+4d} ms  match {r:.2f} "
        f"(misaligned by 300 ms: {off:.2f})  widest {max(row[1] for row in rows):.2f}  "
        f"after the end {late:.2f}  frame {statistics.median(frames):.0f} ms",
        flush=True,
    )
    assert abs(shift) <= 80 and r > off + 0.2, (name, shift, r, off)
    assert "pcm" not in clips[0] or r > 0.8, (name, r)
    assert {"think", "speak"} <= states, states
    assert late < 0.05, late
    return shift


def main():
    errors, parts = [], sys.argv[3:] or ["ws", "rtc", "spoken"]
    with sync_playwright() as pw:
        browser = launch(pw)
        for transport in [t for t in ("ws", "rtc") if t in parts]:
            page = enter(browser, errors, transport)
            page.evaluate(RECORD)
            ids = page.evaluate("roles.map(r=>r.id)")
            assert len(ids) == 10, ids
            for role in ids if transport == "ws" else ids[:1]:
                if page.evaluate("role.id") != role:
                    choose(page, role)
                sync(page, f"{transport}/{role}", "请用两句话介绍一下你自己")
            # Cutting the answer shuts the mouth with the sound.
            page.evaluate("log.length=0")
            ask(page, "请讲一个关于海边的故事")
            page.wait_for_function(
                "()=>window.avatar.speaking&&window.avatar.open>.4", timeout=40000
            )
            cut = page.evaluate(
                "()=>{const t=performance.now();$('cut').click();return t}"
            )
            page.wait_for_timeout(700)
            rows = [r for r in page.evaluate("log") if r[2] >= cut]
            shut = next(r[2] for r in rows if r[1] < 0.08) - cut
            assert all(r[1] < 0.08 for r in rows if r[2] > cut + shut), "mouth reopened"
            print(f"{transport}: mouth shut {shut:.0f} ms after the cut", flush=True)
            assert shut < 200
            page.evaluate("()=>{localStorage.clear()}")
            page.close()
        browser.close()

        # Spoken reactions, through microphone, recognition and the intent classifier.
        for clip, expected in (
            (("ok", "nod"), ("stop", "shut")) if "spoken" in parts else ()
        ):
            browser = launch(pw, clip)
            page = enter(browser, errors)
            page.evaluate(RECORD)
            page.evaluate(
                """()=>{window.seen=[];const a=window.avatar
                for(const [what,name] of [['nod','nod'],['shut','hush']]){
                  const real=a[name].bind(a)
                  // Speech arrives in pieces; it may just be between two of them.
                  a[name]=x=>{seen.push([what,performance.now(),a.speaking||active]);real(x)}}}"""
            )
            ask(page, "请讲一个关于海边的长故事")
            page.wait_for_function("()=>window.avatar.speaking", timeout=40000)
            page.evaluate("()=>{seen.length=0;log.length=0}")
            page.click("#mic")
            page.wait_for_function(
                f"()=>seen.some(s=>s[0]==='{expected}')", timeout=30000
            )
            page.wait_for_timeout(900)
            seen, rows = page.evaluate("seen"), page.evaluate("log")
            attended = any(r[3] == "attend" for r in rows)
            at = next(s for s in seen if s[0] == expected)
            print(
                f"spoken '{clip}': {expected}, was speaking {at[2]}, turned to listen {attended}"
            )
            assert at[2] and attended
            if expected == "nod":
                before = [r[4] for r in rows if at[1] - 400 < r[2] < at[1]]
                during = [r[4] for r in rows if at[1] < r[2] < at[1] + 450]
                dip = max(during) - statistics.mean(before)
                print(
                    f"  head dipped {dip:.3f} rad and the answer went on: {page.evaluate('window.avatar.speaking||playing.size>0')}"
                )
                assert dip > 0.04
            if OUT:
                page.screenshot(path=OUT / f"spoken-{clip}.png")
            browser.close()
    assert not errors, errors
    print("PASS")


if __name__ == "__main__":
    main()
