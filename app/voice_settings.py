"""What can be changed on the settings page, and where it is kept.

``voice_data/settings.json`` is readable by its owner only and never published. It holds
the changed settings and the API keys. A key belongs to the address it was entered for, so
changing the address never sends it to somebody else, and it is never sent to the page.
"""

import ipaddress
import json
import os
from dataclasses import fields
from pathlib import Path
from urllib.parse import urlsplit

from voice_config import Settings, settings, variable

FILE = Path(__file__).resolve().parent.parent / os.environ.get(
    "STREAM_SETTINGS_FILE", "voice_data/settings.json"
)
# Settings on the page. Numbers come with their range, texts with their longest length.
LIMITS = {
    "provider": None,
    "model": 120,
    "api_url": 200,
    "api_model": 120,
    "api_extra": 500,
    "api_fallback": None,
    "helper_model": 120,
    "embed_model": 120,
    "llm_temperature": (0.05, 1.5),
    "llm_max_tokens": (40, 1000),
    "persona": 200,
    "speculate": None,
    "semantic_intent": None,
    "turn_detect": None,
    "turn_hold": (0.5, 5.0),
    "remind": None,
    "expressive": None,
    "expressive_keep_alive": (10.0, 3600.0),
}
NEEDED = ("model", "embed_model")  # these must not be empty
# The page has to connect again before a change of these is noticed.
RELOAD = {"turn_detect", "expressive", "remind"}
DEFAULTS = {f.name: f.default for f in fields(Settings)}


class Invalid(ValueError):
    """Not acceptable; the message is meant for the user."""


def address(url):
    """A checked service address without a trailing slash."""
    url = url.strip().rstrip("/").removesuffix("/chat/completions")
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        parts.port  # noqa: B018 - raises for a port that is no number
    except ValueError:
        raise Invalid("接口地址无效") from None
    if parts.scheme not in ("http", "https") or not host:
        raise Invalid("接口地址须以 https:// 开头")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise Invalid("接口地址不能包含账号、密钥或查询参数")
    if parts.scheme == "http" and not near(host):
        raise Invalid("公网地址须使用 https://，避免密钥明文传输")
    return url


def near(host):
    """Whether ``host`` is this computer or in the local network."""
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def extra(text):
    """The additional request parameters as a dictionary."""
    try:
        value = json.loads(text or "{}")
    except ValueError:
        raise Invalid('附加参数须为 JSON 格式，例如 {"top_p": 0.8}') from None
    if not isinstance(value, dict):
        raise Invalid("附加参数须为 JSON 对象")
    return value


def clean(name, value):
    """``value`` for the setting ``name``, checked."""
    if name not in LIMITS:
        raise Invalid(f"未知设置项：{name}")
    kind, limit = type(DEFAULTS[name]), LIMITS[name]
    if kind is bool:
        if not isinstance(value, bool):
            raise Invalid(f"{name} 须为布尔值")
        return value
    if kind in (int, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise Invalid(f"{name} 须为数字")
        if not limit[0] <= value <= limit[1]:
            raise Invalid(f"{name} 须在 {limit[0]:g} 到 {limit[1]:g} 之间")
        return kind(value)
    if not isinstance(value, str):
        raise Invalid(f"{name} 须为文本")
    value = " ".join(value.split())
    if name == "provider":
        if value not in ("ollama", "api"):
            raise Invalid("模型服务类型无效")
        return value
    if len(value) > limit:
        raise Invalid(f"{name} 最多 {limit} 个字")
    if name in NEEDED and not value:
        raise Invalid("模型名称不能为空")
    if name == "api_url" and value:
        return address(value)
    if name == "api_extra":
        extra(value)
    return value


class Store:
    """The settings file."""

    def __init__(self, path=FILE, env=None):
        self.path, self.env = Path(path), os.environ if env is None else env
        self.keys = {}
        self.saved = {}

    def locked(self):
        """Settings fixed by an environment variable."""
        return [n for n in LIMITS if self.env.get(variable(n))]

    def load(self):
        """Read the file into ``settings``. What is no longer valid is left out."""
        try:
            data = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            return
        locked = self.locked()
        for name, value in (data.get("settings") or {}).items():
            try:
                self.saved[name] = clean(name, value)
            except Invalid:
                continue
        settings.update({n: v for n, v in self.saved.items() if n not in locked})
        self.keys = {
            str(url): str(key) for url, key in (data.get("keys") or {}).items() if key
        }

    def save(self, changes, key=None):
        """Check and apply ``changes`` and write them down. ``key`` is the API key for the
        address in use; None keeps it and "" forgets it. Returns the names that changed."""
        changes = {n: clean(n, v) for n, v in changes.items()}
        if fixed := [n for n in self.locked() if n in changes]:
            raise Invalid("以下设置由环境变量指定，无法在页面修改：" + "、".join(fixed))
        after = {**{n: getattr(settings, n) for n in LIMITS}, **changes}
        if after["provider"] == "api" and not (after["api_url"] and after["api_model"]):
            raise Invalid("使用在线 API 需填写接口地址和模型名称")
        keys = dict(self.keys)
        if key is not None and after["api_url"]:
            if key := check_key(key):
                keys[after["api_url"]] = key
            else:
                keys.pop(after["api_url"], None)
        changed = {n for n, v in changes.items() if v != getattr(settings, n)}
        if keys != self.keys:
            changed.add("key")
        saved = {**self.saved, **changes}
        saved = {n: v for n, v in saved.items() if v != DEFAULTS[n]}
        self.write({"settings": saved, "keys": keys})
        settings.update(changes)
        self.saved, self.keys = saved, keys
        return changed

    def write(self, data):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        part.unlink(missing_ok=True)
        with os.fdopen(
            os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        part.replace(self.path)

    def key(self, url):
        """The API key for an address, or ""."""
        given = self.env.get("STREAM_API_KEY")
        if given and url == self.env.get("STREAM_API_URL"):  # meant for that one only
            return given
        return self.keys.get(url, "")

    def view(self):
        """Everything the page may know. Keys are only reported as present."""
        return {
            "values": {n: getattr(settings, n) for n in LIMITS},
            "limits": {n: v for n, v in LIMITS.items() if isinstance(v, tuple)},
            "locked": self.locked(),
            "host": settings.llm_host,
            "reload": sorted(RELOAD),
            "keys": sorted({u for u in (*self.keys, settings.api_url) if self.key(u)}),
        }


def check_key(key):
    key = key.strip() if isinstance(key, str) else None
    if (
        key is None
        or len(key) > 400
        or not key.isascii()
        or any(c.isspace() for c in key)
    ):
        raise Invalid("API 密钥格式无效")
    return key


store = Store()
