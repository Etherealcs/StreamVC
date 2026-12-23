"""Optional CUDA backend for the bundled single-language VITS graph."""

import re
import sys

import numpy as np

RATE = 16000
DURATIONS = "/Ceil_output_0"  # frames per input symbol, computed inside the graph


def varint(value):
    out = bytearray()
    while True:
        out.append(value & 0x7F | (0x80 if value > 0x7F else 0))
        value >>= 7
        if not value:
            return bytes(out)


def read_varint(data, at):
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at, shift = at + 1, shift + 7
        if byte < 0x80:
            return value, at


def with_output(model, name):
    """An ONNX model (bytes) that also returns the internal float tensor ``name``.

    ONNX files are protobuf, where fields may come in any order, so one more
    ``GraphProto.output`` entry can be appended without the onnx package.
    """
    tag = name.encode()
    if tag not in model:
        raise ValueError(f"{name} is not in this model")
    # ValueInfoProto{name=1, type=2{tensor_type=1{elem_type=1: FLOAT}}}
    info = b"\x0a" + varint(len(tag)) + tag + b"\x12\x04\x0a\x02\x08\x01"
    extra = b"\x62" + varint(len(info)) + info  # GraphProto field 12
    at, parts = 0, []
    while at < len(model):
        start = at
        key, at = read_varint(model, at)
        if key & 7 == 2:
            size, body = read_varint(model, at)
            at = body + size
            if key >> 3 == 7:  # ModelProto.graph
                parts += [varint(key), varint(size + len(extra)), model[body:at], extra]
                continue
        elif key & 7 == 0:
            _, at = read_varint(model, at)
        else:
            raise ValueError("unexpected field in ONNX file")
        parts.append(model[start:at])
    return b"".join(parts)


class FastVits:
    def __init__(self, root):
        sys.path.insert(0, str(root / "gpu"))
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CPU only")
        import onnxruntime as ort

        folder = root / "vits-zh-hf-fanchen-C"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        model = (folder / (folder.name + ".onnx")).read_bytes()
        try:
            model = with_output(model, DURATIONS)
        except ValueError:
            pass  # another model: speech works, mouth shapes are estimated from audio
        self.session = ort.InferenceSession(
            model,
            sess_options=options,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "cudnn_conv_use_max_workspace": "0",
                        "gpu_mem_limit": 2 * 1024**3,
                    },
                ),
                "CPUExecutionProvider",
            ],
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA provider not active")
        ids = {
            s.rsplit(" ", 1)[0]: int(s.rsplit(" ", 1)[1])
            for s in (folder / "tokens.txt").read_text("utf-8").splitlines()
        }
        self.symbols = {i: s for s, i in ids.items()}
        self.lex = {s: [i] for s, i in ids.items()}
        for line in (folder / "lexicon.txt").read_text("utf-8").splitlines():
            word, *phones = line.split()
            if phones and all(p in ids for p in phones):
                self.lex[word] = [ids[p] for p in phones]
        self.synthesize("你好。")

    def encode(self, text):
        text = re.sub(r'\s+|[「」“”‘’"《》]', "", text).translate(
            str.maketrans(",;:!?.；：、", "，，，！？。，，，")
        )
        if re.search("[0-9a-zA-Z]", text):
            return None
        result = [0]
        while text:
            for size in range(min(8, len(text)), 0, -1):
                phones = self.lex.get(text[:size])
                if phones:
                    for token in phones:
                        result.extend([token, 0])
                    text = text[size:]
                    break
            else:
                return None
        return result if len(result) > 1 else None

    def synthesize(self, text):
        found = self.speak(text)
        return None if found is None else found[0]

    def speak(self, text):
        """(samples, [(symbol, start, end) in seconds]), or None for text it cannot read."""
        ids = self.encode(text)
        if ids is None:
            return None
        out = self.session.run(
            None,
            dict(
                x=np.array([ids], dtype=np.int64),
                x_length=np.array([len(ids)], dtype=np.int64),
                noise_scale=np.array([0.45], np.float32),
                length_scale=np.array([1 / 1.08], np.float32),
                noise_scale_w=np.array([0.45], np.float32),
                sid=np.array([0], dtype=np.int64),
            ),
        )
        raw = out[0].reshape(-1)
        if not raw.size or not np.isfinite(raw).all():
            raise ValueError("bad VITS output")
        spans = []
        if len(out) > 1:
            ends = np.cumsum(out[1].reshape(-1))
            ends = ends * (len(raw) / RATE / max(ends[-1], 1))
            starts = np.concatenate([[0.0], ends[:-1]])
            spans = [
                (self.symbols[i], float(a), float(b))
                for i, a, b in zip(ids, starts, ends, strict=True)
            ]
        return raw, spans
