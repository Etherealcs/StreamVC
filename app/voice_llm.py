"""The language model behind the assistant: a local Ollama model, or an online service.

Both offer the same five things: ``warm``, ``ask`` (stream an answer), ``decide`` (a step
that is bound to choose a tool), ``pick`` (one label out of several) and ``look`` (find out
what the model can do). Messages and tool calls have Ollama's shape everywhere in this
project; ``Online`` translates them for services that speak the OpenAI chat format.

What only some models understand is found out, not configured: for a local model from its
chat template, for a service from the parameters it rejects.
"""

import json
import logging
import re
from contextlib import aclosing
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from voice_settings import near
from voice_tools import REPLY, read_calls

log = logging.getLogger("uvicorn.error")

# How Qwen's chat templates write a call: <tool_call> {"name": "{{ .Function.Name }}" …
_CALL_FORM = re.compile(r'<tool_call>\s*(?:\{\{[^}]*\}\}\s*)?\{"name": "\{\{')
OPENING = '<tool_call>\n{"name": "'
DECIDE = (
    "（系统提示：现在只决定下一步。还需要查询、新增、修改、删除或记录，就调用对应工具，"
    "参数照抄用户原话，要改几件事就调用几次；"
    f"信息已经够了，或与日程、便签、音效无关，就调用 {REPLY}。）"
)
NOTHING = {
    "type": "function",
    "function": {
        "name": REPLY,
        "description": "不需要查询或修改任何东西时调用，表示直接回答用户",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


class ModelError(RuntimeError):
    """The model could not answer. The message is meant for the user."""


class Down(ModelError):
    """An online service cannot be used at all at the moment."""


def explain(status):
    """What an HTTP error of an online service means for the user."""
    known = {
        401: "API 密钥无效或已过期",
        402: "账户余额不足",
        403: "无权访问该模型",
        404: "接口地址或模型名称有误",
        429: "请求过于频繁或额度已用尽",
    }
    if status in known:
        return known[status]
    return "服务端错误" if status >= 500 else "请求被服务端拒绝"


@dataclass(frozen=True)
class Traits:
    """What a local model can do, read from its description."""

    tools: bool = True
    # Its template writes calls as <tool_call>{"name": …} and leaves the last answer open,
    # so an answer can be begun for it.
    begun: bool = True
    think: bool = False  # it would reason aloud unless told not to


def traits(described):
    """``Traits`` from Ollama's ``/api/show``."""
    able = described.get("capabilities") or ["completion", "tools"]
    template = described.get("template") or ""
    return Traits(
        tools="tools" in able,
        begun=bool(_CALL_FORM.search(template)) and "if not $last" in template,
        think="thinking" in able,
    )


class Local:
    """A model of the local Ollama server."""

    def __init__(self, http, name, settings):
        self.http, self.name, self.settings = http, name, settings
        self.traits = Traits()

    def body(self, messages, limit, warmth=0.0, **more):
        body = {
            "model": self.name,
            "messages": messages,
            "stream": False,
            "keep_alive": self.settings.llm_keep_alive,
            "options": {
                "num_ctx": self.settings.llm_ctx,
                "num_predict": limit,
                "temperature": warmth,
            },
            **more,
        }
        if self.traits.think:
            body["think"] = False
        return body

    async def post(self, body, **more):
        res = await self.http().post("/api/chat", json=body, **more)
        if res.status_code == 400:
            log.warning("local model refused a request: %s", res.text[:200])
        res.raise_for_status()
        return res.json()["message"]

    async def look(self):
        """Find out what the model can do. Unknown models are treated like Qwen2.5."""
        res = await self.http().post("/api/show", json={"model": self.name}, timeout=5)
        if res.status_code == 404:
            raise ModelError(f"未找到本地模型 {self.name}，请先下载或在设置中更换")
        res.raise_for_status()
        self.traits = traits(res.json())
        return self.traits

    async def warm(self, system, tools):
        """Load the model and let it read the system prompt and the tools once."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": "你好"},
        ]
        more = {"tools": tools} if self.traits.tools else {}
        await self.post(self.body(messages, 1, **more))

    async def rest(self):
        """Free its graphics memory."""
        await self.http().post(
            "/api/generate", json={"model": self.name, "keep_alive": 0}, timeout=10
        )

    async def pick(self, prompt, content, key, options):
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": content},
        ]
        form = {
            "type": "object",
            "properties": {key: {"type": "string", "enum": list(options)}},
            "required": [key],
        }
        message = await self.post(self.body(messages, 40, format=form), timeout=20)
        return json.loads(message["content"])[key]

    async def decide(self, system, messages, tools):
        """One step that is bound to call tools; ``[]`` when it only wants to reply.

        The answer is begun for the model with the opening of a tool call, so it can only
        fill in a name and arguments. A JSON grammar would do the same, but together with
        tools it costs the model server about a second per request. Models with another
        call format get a tool that stands for "no tool" instead.
        """
        if not self.traits.tools:
            return []
        limit = self.settings.llm_max_tokens
        asked = [
            {"role": "system", "content": system},
            *messages,
            {"role": "user", "content": DECIDE},
        ]
        if self.traits.begun:
            asked.append({"role": "assistant", "content": OPENING})
            body = self.body(asked, limit, tools=tools)
            body["options"]["stop"] = [REPLY + '"']
            message = await self.post(body, timeout=20)
            calls = read_calls(OPENING + (message.get("content") or ""))
        else:
            body = self.body(asked, limit, tools=[*tools, NOTHING])
            message = await self.post(body, timeout=20)
            calls = read_calls(message.get("content") or "")
        return calls + [c["function"] for c in message.get("tool_calls") or ()]

    def ask(self, system, messages, tools=None, opening=""):
        """Stream an answer as text and tool calls. ``opening`` is written for the model,
        which goes on from there; it comes first in the stream."""
        return aloud(self.stream(system, messages, tools, opening))

    async def stream(self, system, messages, tools, opening):
        opening = opening if self.traits.begun else ""
        begun = [{"role": "assistant", "content": opening}] if opening else []
        body = self.body(
            [{"role": "system", "content": system}, *messages, *begun],
            self.settings.llm_max_tokens,
            self.settings.llm_temperature,
            stream=True,
        )
        if tools and self.traits.tools:
            body["tools"] = tools
        async with self.http().stream("POST", "/api/chat", json=body) as res:
            res.raise_for_status()
            if opening:
                yield opening
            async for line in res.aiter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                if "error" in obj:
                    raise ModelError("本地模型运行出错")
                if obj.get("message", {}).get("thinking"):
                    yield THOUGHT
                for call in obj.get("message", {}).get("tool_calls") or ():
                    yield call
                if chunk := obj.get("message", {}).get("content"):
                    yield chunk
                if obj.get("done"):
                    return
            raise ModelError("本地模型响应中断")


THOUGHT = object()  # in a stream: the model reasons, which is not for the user


_TAG = re.compile("</?think>")
_PART = re.compile(
    "<(?:/?(?:t(?:h(?:i(?:nk?)?)?)?)?)?$"
)  # an end that may become a tag


async def aloud(stream):
    """What is meant to be said: a model's reasoning, written as <think>…</think> or
    marked by ``THOUGHT``, is left out. An answer of nothing else is an error."""
    held, inside, thought, said = "", False, False, False

    def heard(text):
        """``text`` as it may be said; not the blank lines around a thought."""
        nonlocal said
        text = "" if inside else text if said else text.lstrip()
        said = said or bool(text)
        return text

    async with aclosing(stream) as parts:
        async for part in parts:
            if part is THOUGHT:
                thought = True
                continue
            if not isinstance(part, str):
                said = True
                yield part
                continue
            held += part
            while tag := _TAG.search(held):
                if text := heard(held[: tag.start()]):
                    yield text
                if tag[0] == "</think>" and not inside:
                    return  # the end of a thought nobody saw begin: no more to say
                held, inside, thought = held[tag.end() :], not inside, True
            rest = _PART.search(held)
            free, held = held[: rest.start()] if rest else held, rest[0] if rest else ""
            if text := heard(free):
                yield text
    if text := heard(held):
        yield text
    if thought and not said:
        raise ModelError("该模型仅输出推理过程，不适用于语音对话，请更换模型")


def translate(messages):
    """Ollama's messages in the OpenAI format, where every call and its result share an id
    and arguments are JSON text. Every call gets a result, as services insist on that."""
    out, waiting, count = [], [], 0

    def settle():
        for key in waiting:
            out.append({"role": "tool", "tool_call_id": key, "content": "（没有结果）"})
        waiting.clear()

    for m in messages:
        role, content = m["role"], m.get("content") or ""
        if role == "tool":
            if waiting:
                key = waiting.pop(0)
                out.append({"role": "tool", "tool_call_id": key, "content": content})
            else:
                out.append({"role": "user", "content": f"（系统信息：{content}）"})
            continue
        settle()
        if not (calls := m.get("tool_calls")):
            out.append({"role": role, "content": content})
            continue
        sent = []
        for call in calls:
            count += 1
            waiting.append(f"call_{count}")
            f = call.get("function") or {}
            text = json.dumps(f.get("arguments") or {}, ensure_ascii=False)
            sent.append(
                {
                    "id": waiting[-1],
                    "type": "function",
                    "function": {"name": f.get("name") or "unknown", "arguments": text},
                }
            )
        out.append({"role": "assistant", "content": content, "tool_calls": sent})
    settle()
    return out


def arguments(text):
    """The arguments of a call; unusable ones become empty and are reported by the tool.
    An argument that is null was left out."""
    try:
        value = json.loads(text or "{}")
    except ValueError:
        return {}
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if v is not None}


def quiet(url):
    """The parameter that turns off thinking aloud at this service. A spoken answer cannot
    wait for it."""
    host = urlsplit(url).hostname or ""
    if host.endswith("deepseek.com"):
        return {"thinking": {"type": "disabled"}}
    if host.endswith(("aliyuncs.com", "siliconflow.cn", "siliconflow.com")):
        return {"enable_thinking": False}
    return {}


class Online:
    """A model behind an OpenAI-compatible ``/chat/completions``."""

    def __init__(self, url, name, key, settings, extra=None, transport=None):
        self.url, self.name, self.settings = url.rstrip("/"), name, settings
        self.extra = {**quiet(url), **(extra or {})}
        self.refused = set()  # optional parameters this service does not take
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=httpx.Timeout(settings.api_timeout, connect=5.0),
            transport=transport,
            # Through the user's proxy, except for a service on this computer or beside it.
            trust_env=not near(urlsplit(url).hostname or ""),
        )

    async def close(self):
        await self.client.aclose()

    def body(self, messages, limit, warmth=0.0, **more):
        body = {
            "model": self.name,
            "messages": translate(messages),
            "temperature": warmth,
            "max_tokens": limit,
            **self.extra,
            **more,
        }
        for name in self.refused & set(body):
            value = body.pop(name)
            if name == "max_tokens":  # newer OpenAI models renamed it
                body["max_completion_tokens"] = value
        return body

    def learn(self, body, answer):
        """After a rejected request: drop the optional parameter the service complains
        about, or else the next one of them. False when none is left."""
        order = [*self.extra, "tool_choice", "response_format", "temperature"]
        left = [n for n in [*order, "max_tokens"] if n in body]
        named = [n for n in left if n in answer]
        if not (named or left):
            return False
        self.refused.add((named or left)[0])
        log.info("online model does not take %s", (named or left)[0])
        return True

    async def open(self, make):
        """Send ``make()``, again without what the service refuses; the open response."""
        try:
            while True:
                body = make()
                request = self.client.build_request(
                    "POST", self.url + "/chat/completions", json=body
                )
                res = await self.client.send(request, stream=True)
                if res.status_code == 200:
                    return res
                answer = (await res.aread()).decode(errors="replace")
                await res.aclose()
                if res.status_code in (400, 422) and self.learn(body, answer):
                    continue
                log.warning("online model: HTTP %d", res.status_code)
                raise Down(explain(res.status_code))
        except httpx.TimeoutException:
            raise Down("在线模型响应超时") from None
        except httpx.HTTPError as exc:
            log.warning("online model: %s", type(exc).__name__)
            raise Down("无法连接在线模型") from None

    async def once(self, make):
        """A request answered in one piece: the message."""
        res = await self.open(make)
        try:
            data = json.loads(await res.aread())
            return data["choices"][0]["message"]
        except httpx.HTTPError:
            raise Down("在线模型响应中断") from None
        except (ValueError, LookupError, TypeError):
            raise Down("接口响应与 OpenAI 格式不兼容") from None
        finally:
            await res.aclose()

    async def warm(self, system, tools):
        """Check address, key and name, and open the connection for the first question."""
        hello = [
            {"role": "system", "content": system},
            {"role": "user", "content": "你好"},
        ]
        await self.once(lambda: self.body(hello, 1, tools=tools))

    async def look(self):
        return Traits(begun=False)

    async def rest(self):
        await self.close()

    async def pick(self, prompt, content, key, options):
        form = json.dumps({key: "|".join(options)}, ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": f"{prompt}\n输出格式：{form}，只选其中一个。",
            },
            {"role": "user", "content": content},
        ]
        kind = {"type": "json_object"}
        message = await self.once(lambda: self.body(messages, 60, response_format=kind))
        return choice(message.get("content") or "", key, options)

    async def decide(self, system, messages, tools):
        asked = [
            {"role": "system", "content": system},
            *messages,
            {"role": "user", "content": DECIDE},
        ]
        limit = self.settings.llm_max_tokens
        message = await self.once(
            lambda: self.body(
                asked, limit, tools=[*tools, NOTHING], tool_choice="required"
            )
        )
        calls = [c.get("function") or {} for c in message.get("tool_calls") or ()]
        return [
            {"name": f.get("name"), "arguments": arguments(f.get("arguments"))}
            for f in calls
        ] or read_calls(message.get("content") or "")

    def ask(self, system, messages, tools=None, opening=""):
        """Stream an answer. ``opening`` is not used: few services let an answer be begun
        for the model, and the larger models there follow the instruction anyway."""
        return aloud(self.stream(system, messages, tools))

    async def stream(self, system, messages, tools):
        more = {"tools": tools} if tools else {}
        res = await self.open(
            lambda: self.body(
                [{"role": "system", "content": system}, *messages],
                self.settings.llm_max_tokens,
                self.settings.llm_temperature,
                stream=True,
                **more,
            )
        )
        calls, ended = {}, False
        try:
            async for line in res.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    ended = True
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    raise Down("在线模型返回错误")
                for part in obj.get("choices") or ():
                    delta = part.get("delta") or {}
                    if delta.get("reasoning_content"):
                        yield THOUGHT
                    if text := delta.get("content"):
                        yield text
                    for piece in delta.get("tool_calls") or ():
                        call = calls.setdefault(piece.get("index", 0), ["", ""])
                        f = piece.get("function") or {}
                        call[0] += f.get("name") or ""
                        call[1] += f.get("arguments") or ""
                    ended = ended or bool(part.get("finish_reason"))
        except httpx.TimeoutException:
            raise Down("在线模型响应中断（超时）") from None
        except (httpx.HTTPError, ValueError):
            raise Down("在线模型响应中断") from None
        finally:
            await res.aclose()
        if not ended:
            raise Down("在线模型响应中断")
        for _, (name, text) in sorted(calls.items()):
            yield {"function": {"name": name, "arguments": arguments(text)}}

    async def names(self):
        """The models this service offers, for choosing one."""
        try:
            res = await self.client.get(self.url + "/models")
        except httpx.HTTPError:
            raise ModelError("无法连接该地址") from None
        if res.status_code != 200:
            if res.status_code == 404:
                raise ModelError("该接口未提供模型列表，请手动填写模型名称")
            raise ModelError(explain(res.status_code))
        try:
            found = res.json()
            found = found.get("data", []) if isinstance(found, dict) else found
            return sorted({str(m["id"]) for m in found})
        except (ValueError, LookupError, TypeError):
            raise ModelError("无法解析模型列表，请手动填写模型名称") from None


def choice(text, key, options):
    """The label in a model's answer, which may be JSON, wrapped JSON or the bare word."""
    for found in re.findall(r"\{[^{}]*\}", text):
        try:
            value = json.loads(found).get(key)
        except ValueError:
            continue
        if value in options:
            return value
    named = [o for o in options if o in text]
    if len(named) == 1:
        return named[0]
    raise ModelError("在线模型未返回有效选项")
