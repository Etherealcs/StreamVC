"""Has the user finished, or only paused to think?

Two signals are combined. The language model says how likely the sentence so far is to end
here: it is asked for one more token, and the share of full stops among its guesses is the
score. That needs no training and knows the dialogue ("四点" is complete after "几点呢？").
The sound says whether the voice falls as at the end of a sentence. On its own the sound
model calls most short commands unfinished, and the text cannot hear a trailing-off voice.

TurnSense (Apache-2.0, 47M parameters) listens to the last seconds of speech and labels
them complete, incomplete or invalid. The features are the usual 80-bin Kaldi filterbank
with seven stacked frames, written in numpy so that no extra package is needed.
"""

import math
import re
import sys
import threading

import numpy as np

# A constant beginning, so the model server only has to read the last line each time.
SCRIPT = (
    "语音助手的对话记录，标点完整。\n"
    "用户：帮我加个明天上午的会。\n助手：几点？\n用户：十点半。\n助手：好，加上了。\n"
    "用户：后天有什么安排？\n助手：后天没有安排。\n"
    "用户：讲个故事。\n助手：从前有座山，山里有座庙。\n用户：再来一遍。\n助手：好的。\n"
    "用户：推荐一个适合睡前听的故事。\n助手：好的。\n"
    "用户：明天要是有空，帮我加个理发。\n助手：几点？\n用户：三点。\n助手：好的。\n"
    "用户：我想问一下，附近有没有好吃的？\n助手：有的。\n"
)
_TAIL = re.compile(r"[\W_]+$")
ENDS = "。？！.?!\n；;"

RATE = 16000
FRAME, HOP, FFT, MELS = 400, 160, 512, 80
STACK, STRIDE = 7, 6
MAX_SECONDS = 8
COMPLETE = 0


def prompt(text, before=""):
    """The transcript up to the pause. ``before`` is what the assistant said last."""
    line = "助手：" + re.sub(r"\s", "", before)[-40:] + "\n" if before else ""
    # The recognizer always adds a final mark, which would give the answer away.
    return f"{SCRIPT}{line}用户：{_TAIL.sub('', text)[-60:]}"


def ending(guesses):
    """Probability mass of "the sentence ends here" among ``(token, logprob)`` guesses."""
    return sum(
        math.exp(p)
        for t, p in guesses
        if t.startswith("<|") or t.strip(" ")[:1] in tuple(ENDS)
    )


def finished(text, sound, settings):
    """Combine both scores; a missing one (None) leaves the decision to the other."""
    if text is None:
        return True  # the sound alone calls most short commands unfinished
    if sound is None:
        return text >= settings.turn_done
    weight = settings.turn_text_weight
    return weight * text + (1 - weight) * sound >= settings.turn_done


def mel_filters(low=20.0, high=8000.0):
    """Kaldi's triangular filters: linear on the mel scale, over bins 0..N/2-1."""

    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)

    points = np.linspace(mel(low), mel(high), MELS + 2)
    bins = mel(np.arange(FFT // 2) * RATE / FFT)
    left, mid, right = points[:-2, None], points[1:-1, None], points[2:, None]
    up, down = (bins - left) / (mid - left), (right - bins) / (right - mid)
    return np.maximum(0.0, np.minimum(up, down)).astype("float32")


_WINDOW = np.hamming(FRAME).astype("float32")
_FILTERS = mel_filters()


def fbank(x):
    """Log mel filterbank of float samples in [-1, 1], shaped ``(frames, 80)``."""
    x = np.asarray(x, "float32") * 32768.0
    n = 1 + (len(x) - FRAME) // HOP
    at = np.arange(FRAME)[None] + HOP * np.arange(n)[:, None]
    frames = x[at]
    frames = frames - frames.mean(1, keepdims=True)
    first = frames[:, :1] * (1 - 0.97)
    frames = np.hstack([first, frames[:, 1:] - 0.97 * frames[:, :-1]]) * _WINDOW
    power = np.abs(np.fft.rfft(frames, FFT)[:, : FFT // 2]) ** 2
    return np.log(np.maximum(power @ _FILTERS.T, np.finfo("float32").eps)).astype(
        "float32"
    )


def stack(m):
    """Low frame rate: seven neighbouring frames side by side, every sixth frame."""
    rows = -(-len(m) // STRIDE)
    m = np.vstack([np.repeat(m[:1], 3, 0), m, np.repeat(m[-1:], STACK, 0)])
    return np.stack(
        [m[i * STRIDE : i * STRIDE + STACK].reshape(-1) for i in range(rows)]
    )


def read_cmvn(path):
    """Shift and scale vectors of a Kaldi ``am.mvn`` text file."""
    lines = path.read_text("utf-8").split("\n")
    out = []
    for tag in ("<AddShift>", "<Rescale>"):
        i = next(i for i, line in enumerate(lines) if line.split()[:1] == [tag])
        out.append(np.array(lines[i + 1].split()[3:-1], "float32"))
    return out


class TurnDetector:
    def __init__(self, folder, threads=2):
        sys.path.insert(0, str(folder.parent / "gpu"))  # where the installer puts it
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.model = ort.InferenceSession(
            str(folder / "model_int8.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.shift, self.scale = read_cmvn(folder / "am.mvn")
        self.lock = threading.Lock()

    def scores(self, x):
        """Probabilities of (complete, incomplete, invalid) for speech ending in ``x``."""
        x = np.asarray(x, "float32")[-MAX_SECONDS * RATE :]
        if len(x) < FRAME:
            return np.array([0.0, 0.0, 1.0])
        feats = (stack(fbank(x)) + self.shift) * self.scale
        feed = {
            "feats": feats[None].astype("float32"),
            "feat_lengths": np.array([len(feats)], "int64"),
        }
        with self.lock:
            return self.model.run(None, feed)[0][0]  # the graph ends in a softmax

    def complete(self, x):
        """Probability that the speaker is done, judging by the sound."""
        return float(self.scores(x)[COMPLETE])
