"""Choosing a language model: settings, online services, falling back. No network."""

import json
import os
import stat
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

import server
import voice_llm as vl
import voice_runtime as vr
import voice_settings as vs
import voice_voices
from voice_config import settings
from voice_loop import styled
from voice_tools import schema

vr.CALENDAR = ":memory:"
voice_voices.installed = lambda: False
URL = "https://api.example.com/v1"
HEAD = {"x-session": server.token, "host": server.addr}
QWEN = (
    '{{ if .Tools }}<tool_call>\n{{ range .ToolCalls }}{"name": "{{ .Function.Name }}"}'
    "{{ end }}{{ if not $last }}<|im_end|>{{ end }}"
)


def lines(*objects):
    body = "".join(f"data: {json.dumps(o)}\n\n" for o in objects)
    return httpx.Response(200, content=(body + "data: [DONE]\n\n").encode())


def said(text, **more):
    return {"choices": [{"delta": {"content": text}, **more}]}


def message(**fields):
    return httpx.Response(200, json={"choices": [{"message": fields}]})


class Service:
    """An online service that gives the prepared answers and notes the requests."""

    def __init__(self, *answers):
        self.answers, self.seen = list(answers), []

    def __call__(self, request):
        self.seen.append((request, json.loads(request.content or "{}")))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def model(self, url=URL, **more):
        transport = httpx.MockTransport(self)
        return vl.Online(url, "big", "sk-1", settings, transport=transport, **more)


async def collect(stream):
    return [part async for part in stream]


class Translation(TestCase):
    def test_calls_and_results_share_an_id(self):
        call = {"function": {"name": "list_events", "arguments": {"day": "明天"}}}
        out = vl.translate(
            [
                {"role": "user", "content": "明天呢"},
                {"role": "assistant", "content": "", "tool_calls": [call, call]},
                {"role": "tool", "content": "没有", "tool_name": "list_events"},
                {"role": "tool", "content": "有", "tool_name": "list_events"},
            ]
        )
        ids = [c["id"] for c in out[1]["tool_calls"]]
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual([m["tool_call_id"] for m in out[2:]], ids)
        sent = out[1]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(json.loads(sent), {"day": "明天"})

    def test_every_call_gets_a_result_and_no_result_stands_alone(self):
        call = {"function": {"name": "a", "arguments": {}}}
        out = vl.translate(
            [
                {"role": "tool", "content": "多出来的"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "user", "content": "算了"},
            ]
        )
        self.assertEqual(
            [m["role"] for m in out], ["user", "assistant", "tool", "user"]
        )


class Answers(IsolatedAsyncioTestCase):
    async def test_text_and_a_call_in_pieces(self):
        def piece(**f):
            return {
                "choices": [{"delta": {"tool_calls": [{"index": 0, "function": f}]}}]
            }

        service = Service(
            lines(
                said("好"),
                piece(name="add_event", arguments='{"title": '),
                piece(arguments='"组会"}'),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            )
        )
        out = await collect(service.model().ask("系统", [], schema()))
        call = {"function": {"name": "add_event", "arguments": {"title": "组会"}}}
        self.assertEqual(out, ["好", call])
        request, body = service.seen[0]
        self.assertEqual(str(request.url), URL + "/chat/completions")
        self.assertEqual(request.headers["authorization"], "Bearer sk-1")
        self.assertTrue(body["stream"] and body["tools"])

    async def test_an_answer_that_breaks_off_is_an_error(self):
        half = httpx.Response(200, content=b'data: {"choices": [{"delta": {}}]}\n\n')
        with self.assertRaises(vl.Down):
            await collect(Service(half).model().ask("", []))

    async def test_what_the_service_refuses_is_left_out_and_remembered(self):
        no = httpx.Response(400, json={"error": "tool_choice not supported"})
        chosen = {"function": {"name": "reply", "arguments": "{}"}}
        good = [message(tool_calls=[chosen]) for _ in range(2)]
        service = Service(no, *good)
        model = service.model()
        for _ in range(2):
            calls = await model.decide("", [], schema())
            self.assertEqual(calls, [{"name": "reply", "arguments": {}}])
        used = ["tool_choice" in body for _, body in service.seen]
        self.assertEqual(used, [True, False, False])

    async def test_the_renamed_length_limit(self):
        no = httpx.Response(400, text="'max_tokens' is not supported with this model")
        service = Service(no, message(content="好"))
        await service.model().warm("", schema())
        self.assertIn("max_completion_tokens", service.seen[1][1])

    async def test_a_service_that_refuses_everything_ends_in_an_error(self):
        service = Service(*[httpx.Response(400, text="no") for _ in range(9)])
        with self.assertRaises(vl.Down):
            await service.model().pick("", "", "a", ["x"])
        self.assertLess(len(service.seen), 9)

    async def test_thinking_aloud_is_turned_off_where_it_is_known_how(self):
        for url, name in (
            ("https://api.deepseek.com", "thinking"),
            ("https://dashscope.aliyuncs.com/compatible-mode/v1", "enable_thinking"),
        ):
            service = Service(message(content="好"))
            await service.model(url).warm("", [])
            self.assertIn(name, service.seen[0][1])
        self.assertEqual(vl.quiet("https://deepseek.com.evil.example/v1"), {})

    async def test_errors_are_explained_without_the_key(self):
        cases = [
            (httpx.Response(401), "密钥"),
            (httpx.Response(402), "余额"),
            (httpx.Response(429), "频繁"),
            (httpx.Response(503), "服务端"),
            (httpx.ConnectError("sk-1"), "无法连接"),
            (httpx.ReadTimeout("sk-1"), "超时"),
        ]
        for answer, word in cases:
            with self.assertRaises(vl.Down) as caught:
                await Service(answer).model().warm("", [])
            self.assertIn(word, str(caught.exception))
            self.assertNotIn("sk-1", str(caught.exception))

    async def test_a_label_is_found_in_loose_answers(self):
        for text in ('{"a": "yes"}', '```json\n{"a": "yes"}\n```', "yes"):
            self.assertEqual(vl.choice(text, "a", ["yes", "no"]), "yes")
        with self.assertRaises(vl.ModelError):
            vl.choice("yes or no", "a", ["yes", "no"])

    async def test_the_list_of_models(self):
        found = {"data": [{"id": "b"}, {"id": "a"}]}
        service = Service(httpx.Response(200, json=found), httpx.Response(404))
        model = service.model()
        self.assertEqual(await model.names(), ["a", "b"])
        with self.assertRaisesRegex(vl.ModelError, "手动填写"):
            await model.names()


class LocalModels(IsolatedAsyncioTestCase):
    def model(self, service):
        transport = httpx.MockTransport(service)
        client = httpx.AsyncClient(transport=transport, base_url="http://local")
        return vl.Local(lambda: client, "any", settings)

    def test_what_a_model_can_do_is_read_from_its_description(self):
        qwen = {"capabilities": ["completion", "tools"], "template": QWEN}
        self.assertEqual(vl.traits(qwen), vl.Traits(True, True, False))
        other = {
            "capabilities": ["completion", "thinking"],
            "template": "{{ .Prompt }}",
        }
        self.assertEqual(vl.traits(other), vl.Traits(False, False, True))

    async def test_a_model_with_another_call_format(self):
        call = {"function": {"name": "reply", "arguments": {}}}
        done = {"message": {"content": "好"}, "done": True}
        service = Service(
            httpx.Response(200, json={"message": {"tool_calls": [call]}}),
            httpx.Response(200, json=done),
        )
        model = self.model(service)
        model.traits = vl.Traits(tools=True, begun=False, think=True)
        self.assertEqual(await model.decide("", [], schema()), [call["function"]])
        body = service.seen[0][1]
        self.assertEqual(body["messages"][-1]["role"], "user")  # nothing begun for it
        self.assertEqual(body["tools"][-1]["function"]["name"], "reply")
        self.assertIs(body["think"], False)
        self.assertEqual(await collect(model.ask("", [], None, "（")), ["好"])

    async def test_a_model_without_tools_is_not_sent_any(self):
        done = {"message": {"content": "好"}, "done": True}
        service = Service(httpx.Response(200, json=done))
        model = self.model(service)
        model.traits = vl.Traits(tools=False)
        self.assertEqual(await model.decide("", [], schema()), [])
        await collect(model.ask("", [], schema()))
        self.assertNotIn("tools", service.seen[0][1])

    async def test_a_missing_model_is_named(self):
        with self.assertRaisesRegex(vl.ModelError, "未找到本地模型 any"):
            await self.model(Service(httpx.Response(404))).look()


class FallingBack(IsolatedAsyncioTestCase):
    def setUp(self):
        self.runtime = vr.Runtime()
        self.told = []
        self.runtime.listeners.add(self.told.append)
        self.runtime.stands_in = True
        values = {"provider": "api", "api_url": URL, "api_model": "big"}
        patcher = patch.object(vr, "settings", replace(settings, **values))
        patcher.start()
        self.addCleanup(patcher.stop)

    def connect(self, service):
        model = service.model()
        self.runtime.online = lambda: model

    async def near(self, *_):
        yield "本地"

    async def test_the_local_model_stands_in_for_a_while(self):
        service = Service(
            httpx.Response(503), lines(said("线上", finish_reason="stop"))
        )
        self.connect(service)
        with patch.object(vl.Local, "ask", self.near):
            self.assertEqual(await collect(self.runtime.ask([])), ["本地"])
            self.assertEqual(await collect(self.runtime.ask([])), ["本地"])
            self.assertEqual(len(service.seen), 1)  # not asked again at once
            self.runtime.down = 0
            self.assertEqual(await collect(self.runtime.ask([])), ["线上"])
        self.assertEqual(len(self.told), 1)
        self.assertIn("本地模型", self.told[0])

    async def test_no_second_beginning_once_words_were_said(self):
        self.connect(Service(lines(said("我"), {"error": "x"})))
        out = []
        with patch.object(vl.Local, "ask", self.near), self.assertRaises(vl.Down):
            async for part in self.runtime.ask([]):
                out.append(part)
        self.assertEqual(out, ["我"])

    async def test_it_can_be_turned_off(self):
        self.connect(Service(httpx.Response(401)))
        vr.settings.update({"api_fallback": False})
        with self.assertRaises(vl.Down):
            await self.runtime.pick("", "", "a", ["x"])
        self.assertIn("设置", self.told[0])

    async def test_an_odd_answer_is_no_outage(self):
        self.connect(Service(message(content="不知道")))
        with self.assertRaises(vl.ModelError):
            await self.runtime.pick("", "", "a", ["x", "y"])
        self.assertEqual((self.runtime.down, self.told), (0.0, []))

    async def test_without_a_local_judge_pauses_are_not_judged(self):
        self.runtime.speech = object.__new__(vr.Speech)
        self.runtime.speech.turn = "model"
        self.assertEqual(self.runtime.turn(), "model")
        self.runtime.helped = False
        self.assertIsNone(self.runtime.turn())


class Memory(IsolatedAsyncioTestCase):
    async def loaded(self, *sizes):
        """Warm a model that sits in the graphics memory with these sizes, in turn."""
        left, seen = list(sizes), []

        def server(request):
            path = request.url.path
            seen.append(path)
            if path == "/api/ps":
                size = left.pop(0) if len(left) > 1 else left[0]
                model = {"name": settings.model, "size": 100, "size_vram": size}
                return httpx.Response(200, json={"models": [model]})
            return httpx.Response(200, json={"message": {"content": "好"}})

        runtime = vr.Runtime()
        transport = httpx.MockTransport(server)
        runtime._http = httpx.AsyncClient(transport=transport, base_url="http://local")
        with patch.object(vr.asyncio, "sleep", AsyncMock()):
            try:
                await runtime.warm()
            finally:
                await runtime.shutdown()
        return seen.count("/api/generate")  # times it was unloaded

    async def test_a_model_partly_in_main_memory_is_loaded_again(self):
        self.assertEqual(await self.loaded(100), 0)
        self.assertEqual(await self.loaded(70, 100), 1)
        self.assertEqual(await self.loaded(0), 0)  # no graphics card at all

    async def test_the_user_is_told_when_it_does_not_fit(self):
        with self.assertRaisesRegex(vl.ModelError, "显存不足"):
            await self.loaded(70)


class Judge(IsolatedAsyncioTestCase):
    async def test_a_dropped_model_is_loaded_again(self):
        there = {"logprobs": [{"top_logprobs": [{"token": "。", "logprob": 0.0}]}]}
        slow = httpx.ReadTimeout("loading")
        service = Service(slow, httpx.Response(200, json=there))
        runtime = vr.Runtime()
        transport = httpx.MockTransport(service)
        runtime._http = httpx.AsyncClient(transport=transport, base_url="http://local")
        with self.assertRaises(httpx.TimeoutException):
            await runtime.sentence_end("明天下午")
        await runtime.waking
        limits = [r.extensions["timeout"]["read"] for r, _ in service.seen]
        self.assertEqual(limits, [settings.turn_timeout_text, 60])
        await runtime.shutdown()


class Reasoning(IsolatedAsyncioTestCase):
    async def said(self, *parts):
        async def stream():
            for part in parts:
                yield part

        out = await collect(vl.aloud(stream()))
        return "".join(p for p in out if isinstance(p, str))

    async def test_it_is_not_read_out(self):
        text = "<think>\n先想想\n</think>\n\n你好呀"
        self.assertEqual(await self.said(text), "你好呀")
        self.assertEqual(await self.said(*text), "你好呀")
        self.assertEqual(await self.said(vl.THOUGHT, "好"), "好")
        self.assertEqual(await self.said("一 < 二", "，对"), "一 < 二，对")
        self.assertEqual(await self.said("结尾<th"), "结尾<th")
        self.assertEqual(await self.said(*"好的。</think>我们先看"), "好的。")

    async def test_nothing_but_reasoning_is_an_error(self):
        for parts in (["<think>一直想"], [vl.THOUGHT, vl.THOUGHT]):
            with self.assertRaisesRegex(vl.ModelError, "推理过程"):
                await self.said(*parts)


class Settings(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "new", "settings.json")
        before = replace(settings)
        self.addCleanup(lambda: settings.update(vars(before)))

    def store(self, **env):
        return vs.Store(self.path, env)

    def test_saved_and_read_again(self):
        service = {"provider": "api", "api_url": URL + "/", "api_model": "big"}
        changed = self.store().save({**service, "turn_hold": 3}, "sk-1")
        self.assertEqual(changed, {*service, "turn_hold", "key"})
        if os.name != "nt":  # there the folder decides who may read it
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        settings.update({"provider": "ollama", "turn_hold": 2.0})
        again = self.store()
        again.load()
        self.assertEqual((settings.provider, settings.turn_hold), ("api", 3.0))
        self.assertEqual(again.key(URL), "sk-1")

    def test_a_key_stays_with_its_address(self):
        store = self.store()
        store.save({"api_url": URL, "api_model": "a", "provider": "api"}, "sk-1")
        store.save({"api_url": "https://other.example/v1"})
        self.assertEqual(store.key(settings.api_url), "")
        self.assertEqual(store.key(URL), "sk-1")
        self.assertNotIn("sk-1", json.dumps(store.view()))
        store.save({"api_url": URL}, "")
        self.assertEqual(store.key(URL), "")

    def test_a_key_from_the_environment_is_for_that_address_only(self):
        store = self.store(STREAM_API_KEY="sk-2", STREAM_API_URL=URL)
        self.assertEqual(store.key(URL), "sk-2")
        self.assertEqual(store.key("https://other.example"), "")

    def test_nothing_changes_when_one_value_is_wrong(self):
        for wrong in (
            {"turn_hold": 99},
            {"turn_hold": "3"},
            {"speculate": 1},
            {"provider": "x"},
            {"model": " "},
            {"api_extra": "[1]"},
            {"persona": "长" * 201},
            {"calendar_file": "/etc/passwd"},
            {"provider": "api"},
        ):
            with self.assertRaises(vs.Invalid, msg=str(wrong)):
                self.store().save({"llm_max_tokens": 200, **wrong})
        self.assertEqual(settings.llm_max_tokens, 160)
        self.assertFalse(self.path.exists())

    def test_addresses(self):
        for good in (
            "https://a.example/v1/",
            "http://127.0.0.1:8000/v1",
            "http://[::1]:1",
        ):
            self.assertEqual(vs.address(good), good.rstrip("/"))
        for bad in (
            "a.example",
            "ftp://a",
            "http://a.example",
            "https://k@a",
            "http://a:x",
        ):
            with self.assertRaises(vs.Invalid, msg=bad):
                vs.address(bad)

    def test_the_environment_wins(self):
        self.store().save({"turn_hold": 3.0})
        settings.update({"turn_hold": 2.0})
        store = self.store(STREAM_TURN_HOLD="2.0")
        store.load()
        self.assertEqual(settings.turn_hold, 2.0)
        with self.assertRaisesRegex(vs.Invalid, "环境变量"):
            store.save({"turn_hold": 4.0})

    def test_a_damaged_file_is_ignored(self):
        self.path.parent.mkdir()
        for text in ("{", '{"settings": {"turn_hold": "x", "gone": 1}}'):
            self.path.write_text(text)
            self.store().load()
            self.assertEqual(settings.turn_hold, 2.0)


class Page(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        before = replace(settings)
        self.addCleanup(lambda: settings.update(vars(before)))
        store = vs.Store(Path(folder.name, "settings.json"), {})
        patcher = patch.object(server, "store", store)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(server.app, base_url="http://" + server.addr)

    def test_the_token_is_needed(self):
        for path in ("/api/settings", "/api/models"):
            self.assertEqual(self.client.get(path).status_code, 403)
            self.assertEqual(self.client.post(path, json={}).status_code, 403)

    def test_saving(self):
        with patch.object(vr.Runtime, "switch", AsyncMock()) as switch:
            body = {"changes": {"persona": "叫小海"}}
            res = self.client.post("/api/settings", json=body, headers=HEAD)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["values"]["persona"], "叫小海")
            switch.assert_awaited_once_with({"persona"})
            sent = styled([{"role": "user", "content": "你好"}, {"role": "tool"}])
            self.assertIn("你好（说话方式：叫小海", sent[0]["content"])
            self.assertEqual(sent[1], {"role": "tool"})
            self.assertEqual(styled([]), [])
            body = {"changes": {"persona": 1}}
            res = self.client.post("/api/settings", json=body, headers=HEAD)
            self.assertEqual(res.status_code, 400)

    def test_an_unusable_model_is_reported_but_kept(self):
        trouble = AsyncMock(side_effect=vl.ModelError("未找到本地模型 x"))
        with patch.object(vr.Runtime, "switch", trouble):
            body = {"changes": {"model": "x"}}
            res = self.client.post("/api/settings", json=body, headers=HEAD)
        self.assertEqual(
            (res.status_code, res.json()["note"]), (200, "未找到本地模型 x")
        )
        self.assertEqual(settings.model, "x")

    def test_trying_a_service_with_a_bad_address(self):
        body = {"provider": "api", "url": "http://a.example", "model": "m"}
        res = self.client.post("/api/models/test", json=body, headers=HEAD)
        self.assertEqual(res.status_code, 400)
        self.assertIn("https", res.json()["detail"])
