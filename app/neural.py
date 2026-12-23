"""Voice conversion with RVC models, on whole recordings and on a live stream."""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import correlate, resample_poly

if not os.environ.get("RVC_HOME"):
    raise RuntimeError("没有配置 RVC，见 docs/STUDIO.md")
root = Path(os.environ["RVC_HOME"])
sys.path.insert(0, str(root))
from fairseq import checkpoint_utils  # noqa: E402
from infer.lib.infer_pack import models  # noqa: E402
from infer.lib.rmvpe import RMVPE  # noqa: E402

torch.set_num_threads(2)
device = "cuda" if torch.cuda.is_available() else "cpu"


class Engine:
    def __init__(self):
        self.enc = (
            checkpoint_utils.load_model_ensemble_and_task(
                [str(root / "assets/hubert/hubert_base.pt")]
            )[0][0]
            .float()
            .eval()
            .to(device)
        )
        self.pitch = RMVPE(
            str(root / "assets/rmvpe/rmvpe.pt"), is_half=False, device=device
        )
        self.key = None

    def load(self, path, rate=0):
        key = (str(path), path.stat().st_mtime, rate > 0)
        if key == self.key:
            return
        c = torch.load(path, map_location="cpu", weights_only=True)
        self.ver = c.get("version", "v1")
        if not c.get("f0", 1):
            raise ValueError("仅支持带基频的 RVC v1/v2 推理模型")
        cfg = c["config"]
        cfg[-3] = c["weight"]["emb_g.weight"].shape[0]
        net = (
            models.SynthesizerTrnMs768NSFsid
            if self.ver == "v2"
            else models.SynthesizerTrnMs256NSFsid
        )(*cfg, is_half=False)
        del net.enc_q
        net.load_state_dict(c["weight"], strict=False)
        net.eval().remove_weight_norm()
        index = None
        if rate and path.with_suffix(".index").exists():
            import faiss

            index = faiss.read_index(str(path.with_suffix(".index")))
            self.vec = index.reconstruct_n(0, index.ntotal)
        self.net = net.to(device)
        self.sr = int(cfg[-1])
        self.index = index
        self.key = key

    @torch.inference_mode()
    def run(self, a, shift, rate):
        if np.max(np.abs(a)) < 0.0005:
            return np.zeros_like(a)
        x = resample_poly(a, 1, 3).astype("float32")
        v = torch.from_numpy(x).to(device).view(1, -1)
        h = self.enc.extract_features(
            source=v,
            padding_mask=torch.zeros_like(v, dtype=torch.bool),
            output_layer=9 if self.ver == "v1" else 12,
        )[0]
        if self.ver == "v1":
            h = self.enc.final_proj(h)
        if self.index is not None and rate:
            dist, idx = self.index.search(
                np.ascontiguousarray(h[0].cpu().numpy()), min(8, self.index.ntotal)
            )
            w = 1 / (dist + 1e-6) ** 2
            w[idx < 0] = 0
            w /= w.sum(1, keepdims=True) + 1e-12
            h = (
                h * (1 - rate)
                + rate
                * torch.from_numpy((self.vec[idx] * w[..., None]).sum(1)).to(device)[
                    None
                ]
            )
        h = h.repeat_interleave(2, dim=1)
        f = self.pitch.infer_from_audio(x, thred=0.03) * 2 ** (shift / 12)
        n = min(len(f), h.size(1))
        f = f[:n].astype("float32")
        mel = np.log1p(f / 700)
        ids = np.clip(
            np.rint((mel - np.log1p(50 / 700)) * 254 / np.log(1800 / 750) + 1), 1, 255
        ).astype("int64")

        def T(x):
            return torch.as_tensor(x, device=device)

        y = (
            self.net.infer(h[:, :n], T([n]), T(ids[None]), T(f[None]), T([0]))[0][0, 0]
            .cpu()
            .numpy()
        )
        y = resample_poly(y, 48000, self.sr)
        return np.pad(y[: len(a)], (0, max(0, len(a) - len(y))))


class Stream:
    LAG = 2880 + 960  # output trails input by the lookahead plus the SOLA overlap

    def __init__(self, engine):
        self.engine = engine
        self.hist = np.zeros(24000, "f")
        self.tail = None

    def process(self, x, pitch, rate):
        # retain 500ms history; reserve 60ms of lookahead and an overlap for SOLA
        buf = np.concatenate([self.hist, x])
        self.hist = buf[-24000:]
        y = self.engine.run(buf, pitch, rate)
        p = 24000 - 2880 - 960
        if self.tail is not None:
            z = y[p : p + 1440]
            c = correlate(z, self.tail, "valid") / np.sqrt(
                np.convolve(z * z, np.ones(960), "valid") + 1e-8
            )
            p += int(c.argmax())
            y[p : p + 960] += np.linspace(1, 0, 960) * (self.tail - y[p : p + 960])
        self.tail = y[p + len(x) : p + len(x) + 960].copy()
        return y[p : p + len(x)]
