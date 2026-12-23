"""Single source of truth for tunables.

Every field can be set with ``STREAM_<FIELD>`` (``STREAM_LLM`` for the model name). The
ones on the settings page are kept in ``voice_data/settings.json`` (see voice_settings);
the environment wins over that file. Invalid values fail at start-up instead of
misbehaving later.
"""

import os
from dataclasses import dataclass, fields, replace

_ALIASES = {"model": "STREAM_LLM"}
_FALSE = {"0", "false", "no", "off"}
_TRUE = {"1", "true", "yes", "on"}


def variable(field):
    """The environment variable that sets ``field``."""
    return _ALIASES.get(field, "STREAM_" + field.upper())


@dataclass
class Settings:
    # Who answers: "ollama" (a local model) or "api" (an online service with the OpenAI
    # chat format). An API key is no setting: see voice_settings.
    provider: str = "ollama"
    # Local language model. A server already listening at ``llm_host`` is used as it is;
    # otherwise ``ollama serve`` is started there.
    model: str = "qwen2.5:7b"
    llm_host: str = "127.0.0.1:18644"
    # Online service, for example https://api.deepseek.com
    api_url: str = ""
    api_model: str = ""
    api_extra: str = ""  # more request parameters, as a JSON object
    api_timeout: float = 12.0  # seconds without a word from the service
    api_fallback: bool = True  # answer with the local model while the service fails
    # The small local model that judges whether a sentence is finished, which has to take
    # a few dozen milliseconds. Empty: the local language model does it.
    helper_model: str = ""
    # How the user wants the assistant to talk; added to every message.
    persona: str = ""
    llm_ctx: int = 4096
    llm_max_tokens: int = 160
    llm_temperature: float = 0.35
    llm_keep_alive: str = "3m"
    llm_timeout: float = 45.0
    # Conversation state.
    history_turns: int = 6
    history_chars: int = 1800  # including tool calls and results
    notes_max: int = 4
    max_text_chars: int = 400
    # Tool use. A turn may go back to the model ``tool_steps`` times with results.
    tool_steps: int = 4
    tool_calls: int = 4  # at most this many calls are taken from one model step
    tool_timeout: float = 6.0
    tool_arg_chars: int = 60
    # Events live in one local SQLite file; relative paths start at the project folder.
    calendar_file: str = "voice_data/calendar.db"
    # Expressive voices (Qwen3-TTS, see voice_setup). 0 leaves the VITS and RVC voices.
    expressive: bool = True
    # Unload them this many seconds after the last session closed (about 3.5 GB of GPU
    # memory, which the studio's voice changer may need).
    expressive_keep_alive: float = 120.0
    # Say when an event begins, if a page is open. Seconds between looks.
    remind: bool = True
    remind_every: float = 5.0
    # Judge from sound and wording whether the user has finished (voice_turn.py). The VAD
    # then reports a pause early; an unfinished sentence gets up to ``turn_hold`` seconds
    # of silence to go on. 0 restores the fixed ``vad_min_silence``.
    turn_detect: bool = True
    turn_silence: float = 0.3
    turn_hold: float = 2.0
    turn_done: float = 0.2  # finished when text and sound together score at least this
    turn_text_weight: float = 0.7
    turn_sure: float = 0.9  # the sound alone is enough from here on
    turn_timeout_text: float = 1.0
    # A calendar change nobody confirmed within this many seconds is dropped.
    confirm_timeout: float = 90.0
    # Pipeline and flow control.
    queue_size: int = 3
    # Segments synthesized but not yet played that the pipeline may run ahead of the client.
    ack_window: int = 3
    # After this long without an ACK the client is assumed not to send them; stop gating.
    ack_stall_timeout: float = 8.0
    turn_timeout: float = 90.0
    # Voice activity and partial recognition (one frame is 32 ms).
    vad_min_speech: float = 0.16
    vad_min_silence: float = 0.46
    vad_max_speech: float = 18.0
    preroll_frames: int = 10
    max_capture_frames: int = 600
    quiet_level: float = 0.016
    quiet_frames: int = 5
    partial_first: int = 16
    partial_every: int = 24
    # Consecutive partial transcripts that must agree a "new question" is speaking
    # before output is cut. A stop phrase cuts at once. 1 restores the old behaviour.
    interrupt_confirm: int = 2
    # With one such vote pending, re-check after this many frames instead of waiting
    # for the next regular beat (8 frames = 256 ms).
    interrupt_recheck_frames: int = 8
    # Speculative generation on a stable partial transcript.
    speculate: bool = True
    spec_min_chars: int = 5
    # Optional WebRTC transport (the WebSocket path is always available).
    rtc: bool = True
    # Local addresses offered as ICE candidates: "auto" (the default route's address),
    # "loopback", "all", or a comma separated list of IPs.
    rtc_bind: str = "auto"
    # Assumed delay between the last RTP packet leaving and the sound being heard;
    # used to acknowledge a segment as played. Round-trip time is added when known.
    rtc_playout_ms: int = 100
    rtc_connect_timeout: float = 20.0
    rtc_uplink_blocks: int = 200  # queued 32 ms microphone blocks before dropping
    # RVC voices that ship a FAISS feature index blend retrieved training-set features
    # into the converted speech. 0 < rate <= 1; STREAM_RVC_INDEX=0 turns retrieval off.
    # A streaming recognizer (voice_models/streaming) decodes each captured block once,
    # instead of re-decoding all accumulated audio for every preview. The offline
    # SenseVoice model still produces the final transcript. Falls back when absent.
    asr_streaming: bool = True
    # Classify what is said over the assistant by meaning (embedding retrieval, then the
    # language model for unclear cases) instead of only keyword rules.
    semantic_intent: bool = True
    embed_model: str = "bge-m3"
    # How close the nearest example must be to be trusted without the language model.
    # Treating speech as agreement or a bare stop throws the user's words away, so those
    # labels need a closer match than a request does.
    semantic_sure: float = 0.7
    semantic_sure_discard: float = 0.85
    # Speech unlike every agreement and stop example is new content: answer it.
    semantic_novel: float = 0.7
    semantic_margin: float = 0.03  # required gap to the runner-up label
    semantic_timeout: float = 3.0
    # Kept loaded longer than the chat model: it is only used on barge-in, and reloading
    # it (about 2.5 s) would delay that decision. It holds about 1 GB of GPU memory.
    embed_keep_alive: str = "30m"
    # After a GPU synthesis failure the session is rebuilt in the background; the delay
    # doubles from this many seconds, up to 32 times, while rebuilding keeps failing.
    tts_gpu_retry: float = 2.0
    # Convert the first segment of each answer in 200 ms chunks joined with SOLA, so the
    # first sound is ready sooner (about 160 ms measured). Later segments are converted
    # whole: chunking costs several times the compute and slightly lowers intelligibility.
    rvc_chunked: bool = True
    # Sessions served at the same time. Each has its own VAD, recognizer stream, history
    # and playback window; the models, GPU and language-model server are shared.
    max_sessions: int = 4
    # Wait for the single RVC engine (it holds one voice at a time) before giving up.
    rvc_wait: float = 15.0
    rvc_index: bool = True
    rvc_index_rate: float = 0.5

    def __post_init__(self):
        if not 0 < self.rvc_index_rate <= 1:
            raise ValueError("STREAM_RVC_INDEX_RATE must be in (0, 1]")
        if self.provider not in ("ollama", "api"):
            raise ValueError('STREAM_PROVIDER must be "ollama" or "api"')

    def update(self, values):
        """Change fields in place: every module holds this same object."""
        checked = replace(self, **values)  # raises before anything is changed
        for name in values:
            setattr(self, name, getattr(checked, name))

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        values = {}
        for field in fields(cls):
            name = variable(field.name)
            raw = env.get(name)
            if raw is None or raw == "":
                continue
            values[field.name] = cls._parse(name, raw, field.default)
        return cls(**values)

    @staticmethod
    def _parse(name, raw, default):
        kind = type(default)
        try:
            if kind is bool:
                text = raw.strip().lower()
                if text not in _FALSE | _TRUE:
                    raise ValueError("expected 0/1")
                return text in _TRUE
            value = kind(raw)
        except ValueError as exc:
            raise ValueError(f"{name}={raw!r} is invalid ({exc})") from None
        if kind in (int, float) and value <= 0:
            raise ValueError(f"{name}={raw!r} must be positive")
        if kind is str and not value.strip():
            raise ValueError(f"{name} must not be blank")
        return value

    @property
    def llm_address(self):
        host, _, port = self.llm_host.rpartition(":")
        return host, int(port)

    @property
    def llm_url(self):
        return "http://" + self.llm_host


settings = Settings.from_env()
