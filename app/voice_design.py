"""Invent voices from a description, with one reference clip per mood.

    voice_design.py                      make every voice listed below that is missing
    voice_design.py an vivi              make these again
    voice_design.py --new ID 名称 描述 [角色]
                                         add a voice of your own; 角色 is the character it
                                         looks like, for example uncle (else it is guessed)
    voice_design.py --choose [ID ...]    pick again among the takes made earlier
    voice_design.py --more MOOD ID ...   make further takes of one mood, then pick again

Qwen3-TTS VoiceDesign speaks each reference sentence several times. Kept is the take that
the recognizer reads back correctly, that sounds most like the calm clip of the same voice,
and whose pitch moves the way the mood should. The result is ``voices/<id>.npz`` (what the
speech engine needs) and ``voices/<id>/<mood>.wav`` (to listen to).
Runs in the assistant's environment and starts itself again in the Qwen one.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent  # the project folder
VOICES = HERE / "voices"
ENV = HERE / "voice_models" / "qwen" / "env" / "bin" / "python"
MODEL = HERE / "voice_models" / "qwen" / "design"
WORK = HERE / "voice_models" / "qwen" / "takes"  # all takes; may be deleted any time
TAKES = 4
LOUDNESS = 0.12  # RMS that all voices of the assistant are brought to
# mood: (sentence, how to say it, pitch against the calm clip in semitones, from and to)
MOODS = {
    "calm": (
        "今天的天气还不错，下午有空的话，可以出去走一走。",
        "语气平和自然，像朋友聊天，语速适中。",
        (0, 0),
    ),
    "gentle": (
        "别难过了，你已经做得很好了，慢慢来就行。",
        "温柔、心疼地安慰对方，语速放慢，声音轻一点。",
        (-4, 0.5),
    ),
    "happy": (
        "今天真是个好日子，我们一起去吃点好吃的吧！",
        "开心轻快，带着笑意，有点俏皮。",
        (1, 6),
    ),
    "excited": (
        "天哪，我们真的赢了！快来庆祝一下！",
        "很惊喜、很激动，但还是平时的嗓音，不要尖叫。",
        (3, 9),
    ),
    "serious": (
        "这件事情很重要，请你一定要记在心上，不要忘了。",
        "认真、郑重地叮嘱，吐字清楚，语速稍慢。",
        (-3, 2),
    ),
    "sorry": (
        "不好意思，这次是我没有做好，让你久等了。",
        "诚恳地道歉，有点不好意思，声音放低。",
        (-4, 1),
    ),
}
# id: (name on the page, description)
CAST = {
    "an": (
        "安 · 清亮自然",
        "二十岁出头的年轻女生，嗓音清亮自然，像关系很好的朋友在聊天，语气松弛。",
    ),
    "shino": (
        "千驮谷篠 · 低沉清冷",
        "二十多岁的女性，嗓音偏低，沉静克制，说话轻而慢，带一点清冷感。",
    ),
    "victoria": (
        "维多利亚 · 甜美温柔",
        "年轻女性，嗓音甜美柔软，温柔体贴，尾音轻轻上扬。",
    ),
    "vita": (
        "Vita · 清澈利落",
        "年轻女性，嗓音清澈干净，吐字利落，有一点科幻感的冷静，但不生硬。",
    ),
    "vivi": (
        "Vivi · 元气活泼",
        "十八九岁的女生，嗓音偏高，元气满满，活泼俏皮，语速偏快。",
    ),
    "sunny": (
        "小阳 · 阳光男生",
        "二十岁左右的男生，嗓音干净阳光，爽朗亲切，像篮球队的学长。",
    ),
    "uncle": (
        "老周 · 磁性大叔",
        "四十岁左右的男性，嗓音低沉有磁性，沉稳温厚，像深夜电台主持人。",
    ),
    "sister": (
        "知夏 · 知性姐姐",
        "三十岁左右的女性，嗓音成熟圆润，从容知性，说话不紧不慢。",
    ),
    "youth": (
        "阿澈 · 清冷少年",
        "十八岁的男生，变声后的少年音，音调中等，干净清冷，语气淡淡的，但不冷漠。",
    ),
    "grandpa": (
        "乐大爷 · 幽默大爷",
        "六十多岁的北方大爷，嗓音沙哑有年代感，幽默风趣，像在讲评书。",
    ),
}


def make(names, moods=None):
    """In the Qwen environment: speak the sentences and measure the takes. With ``moods``
    only these, in addition to the takes that exist."""
    import librosa
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    from voice_qwen_engine import Voice

    designer = Qwen3TTSModel.from_pretrained(
        str(MODEL), device_map="cuda", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    for name in names:
        look = json.loads((WORK / name / "job.json").read_text("utf-8"))["look"]
        for mood in moods or MOODS:
            text, tone, _ = MOODS[mood]
            have = len(list((WORK / name).glob(f"{mood}-*.wav")))
            torch.manual_seed(7 + have)
            sounds, rate = designer.generate_voice_design(
                text=[text] * TAKES,
                language=["Chinese"] * TAKES,
                instruct=[look + tone] * TAKES,
            )
            for take, sound in enumerate(sounds, have):
                sf.write(WORK / name / f"{mood}-{take}.wav", sound, rate)
        print("spoken", name, flush=True)
    del designer
    torch.cuda.empty_cache()
    engine = Voice(learn=True)
    for name in names:
        measured = WORK / name / "takes.json"
        found = json.loads(measured.read_text()) if measured.exists() else {}
        for path in sorted((WORK / name).glob("*.wav")):
            if path.stem in found:
                continue
            x, rate = sf.read(path, dtype="float32")
            x, _ = librosa.effects.trim(x, top_db=38)
            sf.write(path, x, rate)
            codes, speaker = engine.learn(x, rate, MOODS[path.stem.split("-")[0]][0])
            pitch, voiced, _ = librosa.pyin(
                x, fmin=60, fmax=700, sr=rate, frame_length=2048
            )
            found[path.stem] = {
                "seconds": len(x) / rate,
                "pitch": float(np.nanmedian(pitch[voiced])) if voiced.any() else 0.0,
            }
            np.savez(path.with_suffix(".npz"), codes=codes, speaker=speaker)
        measured.write_text(json.dumps(found))


def loudness(path):
    """RMS of the parts where somebody speaks."""
    import soundfile as sf

    x, rate = sf.read(path, dtype="float32")
    size = rate // 25
    frames = np.sqrt((x[: len(x) // size * size].reshape(-1, size) ** 2).mean(1))
    return float(np.sqrt(np.mean(frames[frames > frames.max() * 0.1] ** 2)))


def usable(take):
    return take["match"] >= 0.92 and 1.8 <= take["seconds"] <= 9 and take["pitch"]


def moved(take, calm):
    """Semitones above the calm clip."""
    return 12 * np.log2(take["pitch"] / calm["pitch"])


def score(take, calm, mood):
    """The same person as in the calm clip, with the pitch moved as the mood should."""
    low, high = MOODS[mood][2]
    off = max(low - moved(take, calm), moved(take, calm) - high, 0)
    return float(take["speaker"] @ calm["speaker"]) - 0.05 * off


def middle():
    """The average of all voices. Speaker embeddings share a large common part; only what
    is left after taking this away tells people apart."""
    known = {p.stem: np.load(p)["speaker"] for p in VOICES.glob("*.npz")}
    for path in WORK.glob("*/calm-*.npz"):
        known.setdefault(path.parent.name, np.load(path)["speaker"])
    return np.mean(list(known.values()), 0) if len(known) > 2 else 0.0


def choose(name, recognize, common):
    """The best take per mood, as ``{mood: take}``."""
    import difflib
    import re

    import soundfile as sf

    def words(text):
        return re.sub(r"[\W_]+", "", text)

    folder = WORK / name
    measured = json.loads((folder / "takes.json").read_text())
    takes = {}
    for mood, (text, *_) in MOODS.items():
        for key in (k for k in measured if k.startswith(mood + "-")):
            x, rate = sf.read(folder / f"{key}.wav", dtype="float32")
            data = np.load(folder / f"{key}.npz")
            speaker = data["speaker"] - common
            speaker = speaker / np.linalg.norm(speaker)
            same = difflib.SequenceMatcher(None, words(recognize(x, rate)), words(text))
            takes.setdefault(mood, []).append(
                {
                    **measured[key],
                    "key": key,
                    "codes": data["codes"],
                    "raw": data["speaker"],
                    "speaker": speaker,
                    "match": same.ratio(),
                }
            )
    good = {mood: [t for t in group if usable(t)] for mood, group in takes.items()}
    others = [m for m in MOODS if m != "calm" and good[m]]

    def together(calm):
        """How well a calm clip goes with the best clip of every other mood."""
        return sum(max(score(t, calm, m) for t in good[m]) for m in others)

    best = {}
    if good["calm"]:
        calm = best["calm"] = max(good["calm"], key=together)
        for m in others:
            best[m] = max(good[m], key=lambda t: score(t, calm, m))
        row = " ".join(
            f"{m} {score(t, calm, m):.2f}/{moved(t, calm):+.0f}st"
            for m, t in best.items()
            if m != "calm"
        )
        print(f"  {name}: calm {calm['pitch']:.0f} Hz, {row}")
        if lacking := [m for m in MOODS if not good[m]]:
            print(f"  {name}: no usable take for {lacking}, the calm clip is used")
    if "calm" not in best:
        raise SystemExit(f"{name}: 没有合格的平静语气，请换个描述再试")
    return best


def guess_figure(words):
    """The character that fits a description best."""
    if re.search("[女她娘]|奶奶|婆", words):  # none of the men, whatever the age
        words = re.sub("老人|老头|[五六七八]十", "成熟", words).replace("男", "")
    for figure, signs in (
        ("grandpa", "大爷|爷爷|老人|老头|六十|七十|八十"),
        ("uncle", "大叔|中年.*男|男.*中年|[三四五]十.{0,6}男|男.{0,8}低沉"),
        ("youth", "少年|冷.{0,8}男|男.{0,8}冷"),
        ("sunny", "男"),
        ("sister", "御姐|姐姐|成熟|知性|[三四五]十"),
        ("vivi", "活泼|元气|俏皮|可爱"),
        ("victoria", "甜|温柔|软"),
        ("shino", "低|冷|沉"),
    ):
        if re.search(signs, words):
            return figure
    return "an"


def design(jobs):
    for name, (label, look, *figure) in jobs.items():
        (WORK / name).mkdir(parents=True, exist_ok=True)
        job = {"label": label, "look": look}
        if name not in CAST:
            job["figure"] = figure[0] if figure else guess_figure(label + look)
        job = json.dumps(job, ensure_ascii=False)
        (WORK / name / "job.json").write_text(job, "utf-8")
    subprocess.run([str(ENV), __file__, "--make", *jobs], check=True, cwd=HERE)
    settle(jobs)


def settle(names):
    """Choose among the takes and write the finished voices."""
    from scipy.signal import resample_poly

    from voice_runtime import Speech

    speech, common = Speech(), middle()

    def recognize(x, rate):
        return speech.recognize(resample_poly(x, 2, 3).astype("float32"))

    for name in names:
        job = json.loads((WORK / name / "job.json").read_text("utf-8"))
        best = choose(name, recognize, common)
        (VOICES / name).mkdir(parents=True, exist_ok=True)
        for mood, take in best.items():
            clip = (WORK / name / f"{take['key']}.wav").read_bytes()
            (VOICES / name / f"{mood}.wav").write_bytes(clip)
        texts = {mood: MOODS[mood][0] for mood in best}
        np.savez_compressed(
            VOICES / f"{name}.npz",
            speaker=best["calm"]["raw"],
            texts=json.dumps(texts, ensure_ascii=False),
            gain=LOUDNESS / loudness(WORK / name / f"{best['calm']['key']}.wav"),
            **job,
            **{mood: take["codes"] for mood, take in best.items()},
        )


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--make"]:
        make(args[1:])
    elif args[:1] == ["--extend"]:
        make(args[2:], args[1:2])
    elif args[:1] == ["--more"]:
        command = [str(ENV), __file__, "--extend", *args[1:]]
        subprocess.run(command, check=True, cwd=HERE)
        settle(args[2:])
    elif args[:1] == ["--new"]:
        if len(args) not in (4, 5) or len(args) == 5 and args[4] not in CAST:
            sys.exit(
                "用法：./voice.sh --new 英文代号 名称 描述 [角色]\n角色："
                + " ".join(CAST)
            )
        design({args[1]: args[2:]})
    elif args[:1] == ["--choose"]:
        settle(args[1:] or sorted(p.parent.name for p in WORK.glob("*/takes.json")))
    else:
        wanted = args or [n for n in CAST if not (VOICES / f"{n}.npz").exists()]
        if wanted:
            design({name: CAST[name] for name in wanted})
