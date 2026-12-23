"""Qwen3-TTS (0.6B cloning model) as a streaming voice with moods. Runs in its own
environment (voice_models/qwen/env, see voice_setup.py), started by voice_qwen.py.

A voice is a set of short reference clips, one per mood, made beforehand by voice_design.
The model continues a clip, so it takes over how it was said; who says it comes from the
speaker embedding, which is always that of the calm clip. That keeps the voice the same
person in every mood.

Measured on a TITAN Xp, per second of sound: 2.1 s with the original code, 0.98 s with
faster-qwen3-tts, 0.6 s with the settings here:
- the attention cache covers 512 positions (one sentence) instead of 2048;
- the small code predictor and the decoder run in float32. This card has no bfloat16
  units, and for these two the extra memory is small.

    voice_qwen_engine.py serve <voices folder>
        stdin:  {"op": "speak", "id", "voice", "mood", "text"} and {"op": "stop", "id"}
        stdout: {"id", "n", "last", "error"} per line, each followed by n PCM16 samples
"""

import contextlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent  # the project folder
BASE = HERE / "voice_models" / "qwen" / "base"
RATE = 24000
FRAMES = 12.5  # codec frames per second of sound
POSITIONS = 512
# Frames before a piece that the decoder has to see again. Its transformer looks far back
# but is cheap; its convolutions are the expensive part and only need a few. With these two
# the joined pieces are the same as the sound decoded in one go (117 dB). The usual 25
# frames for both gave 3-22 dB, with small jumps at the joins, and took half as long again.
FAR, NEAR = 160, 10
PIECES = (5, 6, 8, 12)  # frames per piece: a quick first one, then cheaper longer ones


class Voice:
    def __init__(self, learn=False):
        from faster_qwen3_tts import FasterQwen3TTS
        from faster_qwen3_tts.predictor_graph import PredictorGraph

        self.engine = FasterQwen3TTS.from_pretrained(
            str(BASE),
            device="cuda",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            max_seq_len=POSITIONS,
        )
        self.model = self.engine.model.model
        self.codec = self.engine.speech_tokenizer
        self.codec.model.float()
        predictor = self.model.talker.code_predictor.float()
        self.engine.predictor_graph = PredictorGraph(
            predictor,
            predictor.model.config,
            self.model.config.talker_config.hidden_size,
            device="cuda",
            dtype=torch.float32,
            do_sample=True,
            top_k=50,
            temperature=0.9,
        )
        if not learn:  # only needed to take in new reference clips
            self.model.speaker_encoder = None
            self.codec.model.encoder = None
        self.engine.warmup()
        torch.cuda.empty_cache()
        self.voices = {}

    @torch.inference_mode()
    def learn(self, samples, rate, text):
        """``(codes, speaker embedding)`` of a reference clip."""
        quiet = np.zeros(
            rate // 2, "float32"
        )  # else its last sound runs into the speech
        clip = np.concatenate([np.asarray(samples, "float32"), quiet])
        item = self.engine.model.create_voice_clone_prompt(
            ref_audio=(clip, rate), ref_text=text
        )[0]
        codes = item.ref_code.cpu().numpy().astype("int16")
        return codes, item.ref_spk_embedding.float().cpu().numpy().reshape(-1)

    def load(self, folder):
        for path in Path(folder).glob("*.npz"):
            data = np.load(path)
            texts = json.loads(str(data["texts"]))
            speaker = torch.tensor(data["speaker"], device="cuda", dtype=torch.bfloat16)
            self.voices[path.stem] = {
                mood: (
                    {
                        "ref_code": [torch.tensor(data[mood], device="cuda").long()],
                        "ref_spk_embedding": [speaker],
                        "x_vector_only_mode": [False],
                        "icl_mode": [True],
                    },
                    text,
                )
                for mood, text in texts.items()
            }

    @torch.inference_mode()
    def speak(self, text, voice, mood):
        """Yield float32 pieces at 24 kHz while they are being made."""
        from faster_qwen3_tts.streaming import fast_generate_streaming

        moods = self.voices[voice]
        prompt, said = moods.get(mood) or moods["calm"]
        parts = self.engine._prepare_generation(
            text=text, language="Chinese", ref_text=said, voice_clone_prompt=prompt
        )
        _, talker, config, embeds, mask, hidden, pad, ref = parts
        # About 3 frames per character; more than this means the model has lost the text.
        limit = min(POSITIONS - embeds.shape[1] - 2, 30 + 6 * len(text))
        steps = fast_generate_streaming(
            talker=talker,
            talker_input_embeds=embeds.to(torch.bfloat16),
            attention_mask=mask,
            trailing_text_hiddens=hidden,
            tts_pad_embed=pad,
            config=config,
            predictor_graph=self.engine.predictor_graph,
            talker_graph=self.engine.talker_graph,
            max_new_tokens=limit,
            chunk_size=1,
        )
        codes, new, sent = ref, 0, 0
        with contextlib.closing(steps):
            for part, info in steps:
                codes = torch.cat([codes, part])[-FAR - max(PIECES) :]
                new += len(part)
                if new >= PIECES[min(sent, len(PIECES) - 1)] or info["is_final"]:
                    yield self.decode(codes, new)
                    new, sent = 0, sent + 1
        if new:
            yield self.decode(codes, new)

    def decode(self, codes, new):
        """The sound of the last ``new`` frames."""
        decoder = self.codec.model.decoder
        hidden = decoder.pre_conv(decoder.quantizer.decode(codes.T.unsqueeze(0)))
        hidden = decoder.pre_transformer(inputs_embeds=hidden.transpose(1, 2))
        x = hidden.last_hidden_state.permute(0, 2, 1)[..., -NEAR - new :]
        for block in (
            *(b for pair in decoder.upsample for b in pair),
            *decoder.decoder,
        ):
            x = block(x)
        x = x.clamp(-1, 1).float().cpu().numpy().reshape(-1)
        return x[-round(new * RATE / FRAMES) :]


def serve(folder):
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # the libraries print to stdout; keep that away from the protocol
    work, stopped = queue.Queue(), set()

    def listen():
        for line in sys.stdin:
            m = json.loads(line)
            if m["op"] == "stop":
                stopped.add(m["id"])
            else:
                work.put(m)
        os._exit(0)  # the assistant is gone

    def send(key, samples=(), **more):
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        head = {"id": key, "n": len(pcm), "last": False, **more}
        out.write(json.dumps(head).encode() + b"\n" + pcm.tobytes())
        out.flush()

    voice = Voice()
    voice.load(folder)
    first = next(iter(voice.voices))
    for _ in voice.speak("你好呀。", first, "calm"):
        pass
    threading.Thread(target=listen, daemon=True).start()
    send(0, last=True, voices=sorted(voice.voices))
    while True:
        m = work.get()
        key, error = m["id"], None
        began, cpu, made = time.monotonic(), time.process_time(), 0
        try:
            if key not in stopped:
                pieces = voice.speak(m["text"], m["voice"], m["mood"])
                with contextlib.closing(pieces):
                    for piece in pieces:
                        if key in stopped:
                            break
                        send(key, piece)
                        made += len(piece)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:200]
        stopped.discard(key)
        # For the log: how long it took, how busy the processor was meanwhile, and how
        # often graphics memory had to be freed to go on.
        stats = torch.cuda.memory_stats()
        cost = {
            "seconds": round(time.monotonic() - began, 2),
            "cpu": round(time.process_time() - cpu, 2),
            "sound": round(made / RATE, 2),
            "retries": stats.get("num_alloc_retries", 0),
            "free_mb": torch.cuda.mem_get_info()[0] >> 20,
        }
        send(key, last=True, error=error, cost=cost)


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2])
