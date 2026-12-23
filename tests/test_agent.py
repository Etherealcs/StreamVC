"""The agent: dates, tools, the loop, consent, and how speech drives them."""

import asyncio
import dataclasses
import time
from datetime import date, datetime, timedelta
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import voice_agent as va
import voice_calendar as vc
import voice_loop as vl
import voice_voices
from voice_calendar import Calendar
from voice_intent import answer
from voice_numbers import spell
from voice_playback import History, Playback
from voice_tools import (
    FILLERS,
    Change,
    Toolbox,
    ToolError,
    check,
    command,
    is_command,
    read_calls,
)

voice_voices.installed = lambda: False  # as if only the old voices were there

NOW = datetime(2026, 12, 22, 15, 10)  # a Tuesday
TODAY = NOW.date()


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def model(*steps):
    """A scripted model: each step is a list of texts and tool calls."""
    left = list(steps)

    async def ask(messages, tools=None):
        ask.seen.append((messages, tools))
        for item in left.pop(0):
            yield item

    ask.seen = []
    return ask


def toolbox(*events, notes=None):
    calendar = Calendar(":memory:")
    for title, start, minutes in events:
        calendar.add(title, datetime.fromisoformat(start), minutes)
    return Toolbox(calendar, [] if notes is None else notes, clock=lambda: NOW)


MEETING = ("组会", "2026-12-23T10:00", 60)
DENTIST = ("牙医", "2026-12-23T15:00", 60)


class Dates(TestCase):
    def test_days(self):
        cases = {
            "今天": (22, 22),
            "明晚": (23, 23),
            "大后天": (25, 25),
            "周三": (23, 23),
            "周二": (22, 22),
            "这周末": (26, 27),
            "这周": (22, 27),
            "三天后": (25, 25),
            "25号": (25, 25),
            "十二月二十五日": (25, 25),
            "2026-12-31": (31, 31),
        }
        for text, (first, last) in cases.items():
            with self.subTest(text=text):
                expected = (date(2026, 12, first), date(2026, 12, last))
                self.assertEqual(vc.days(text, TODAY), expected)
        self.assertEqual(vc.days("周一", TODAY)[0], date(2026, 12, 28))
        self.assertEqual(vc.days("下周三", TODAY)[0], date(2026, 12, 30))
        self.assertEqual(vc.days("三号", TODAY)[0], date(2027, 1, 3))
        self.assertEqual(vc.days("1月5号", TODAY)[0], date(2027, 1, 5))
        for text in ("", None, "随便", "2月30号", "13月1号"):
            self.assertIsNone(vc.days(text, TODAY))

    def test_moments(self):
        cases = {
            ("明天", "三点"): "23T15:00",
            ("明天", "03:00"): "23T15:00",
            ("明天", "凌晨三点"): "23T03:00",
            ("明天", "晚上八点一刻"): "23T20:15",
            ("明天", "8点"): "23T08:00",
            ("明天", "中午十二点"): "23T12:00",
            ("明天", "晚上十二点"): "24T00:00",
            ("今天", "八点"): "22T20:00",  # eight in the morning is over
            ("今天", "两个小时后"): "22T17:10",
            ("", "一个半小时后"): "22T16:40",
        }
        for (day, clock), expected in cases.items():
            with self.subTest(day=day, clock=clock):
                found = vc.moment(day, clock, NOW)
                self.assertEqual(found, datetime.fromisoformat("2026-12-" + expected))
        # The model dropped "晚上"; the user's own words decide.
        found = vc.moment("明天", "八点", NOW, "明天晚上八点看电影")
        self.assertEqual(found.hour, 20)
        for day, clock in (("明天", ""), ("这周末", "三点"), ("随便哪天", "三点")):
            self.assertIsInstance(vc.moment(day, clock, NOW), str)

    def test_a_wrong_day_from_the_model_is_corrected_by_the_users_words(self):
        tomorrow = (date(2026, 12, 23),) * 2
        for given in ("今天", "12月22日", "", None):
            self.assertEqual(vc.grounded(given, "明天下午三点开会", TODAY), tomorrow)
        # Two days named: the model has to choose.
        said = "把周一的评审改到下周二"
        self.assertEqual(vc.grounded("下周二", said, TODAY)[0], date(2026, 12, 29))

    def test_shifts_count_from_the_event(self):
        cases = {
            "健身推迟一个小时": timedelta(hours=1),
            "牙医提前半小时": timedelta(minutes=-30),
            "往后挪一天": timedelta(days=1),
            "评审延后一周": timedelta(weeks=1),
            "晚二十分钟": timedelta(minutes=20),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(vc.shift(text), expected)
        for text in ("今天晚上有事吗", "推迟吧", ""):
            self.assertIsNone(vc.shift(text))

    def test_corrections_name_only_a_day_or_time(self):
        for text in ("改成六点吧", "不对，是下周四", "四点", "还是后天下午四点吧"):
            self.assertTrue(vc.correction(text, TODAY), text)
        for text in ("明天有什么安排", "再加一个五点的", "不是组会，是例会", "好的"):
            self.assertFalse(vc.correction(text, TODAY), text)

    def test_spoken_forms_have_no_digits(self):
        for hour in range(24):
            for minute in (0, 5, 15, 30, 45):
                text = vc.say_time(datetime(2026, 12, 22, hour, minute))
                self.assertNotRegex(text, r"\d")
        self.assertEqual(vc.say_time(datetime(2026, 12, 22, 14, 0)), "下午两点")
        self.assertEqual(vc.say_day(date(2026, 12, 30), TODAY), "下周三")
        self.assertEqual(vc.say_day(date(2027, 1, 15), TODAY), "一月十五号星期五")
        self.assertEqual(vc.say_length(150), "两个半小时")

    def test_numbers_are_read_the_chinese_way(self):
        cases = {
            "今天是2026年12月22日": "今天是二零二六年十二月二十二日",
            "2026-12-05开会": "二零二六年十二月五日开会",
            "15:00到16:30": "十五点到十六点半",
            "8:05出发": "八点零五分出发",
            "有2个会，在2月2号": "有两个会，在二月二号",
            "涨了3.5%": "涨了百分之三点五",
            "大约3-5分钟": "大约三到五分钟",
            "采样率16000": "采样率一万六千",
            "一共1,234,567人": "一共一百二十三万四千五百六十七人",
            "10050": "一万零五十",
            "电话13800138000": "电话一三八零零一三八零零零",
            "编号007": "编号零零七",
            "没有数字": "没有数字",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(spell(text), expected)

    def test_free_time(self):
        box = toolbox(MEETING, DENTIST)
        gaps = box.calendar.free(date(2026, 12, 23), NOW)
        hours = [(a.hour, b.hour) for a, b in gaps]
        self.assertEqual(hours, [(9, 10), (11, 15), (16, 21)])
        today = box.calendar.free(TODAY, NOW)
        self.assertEqual(today[0][0], datetime(2026, 12, 22, 15, 30))

    def test_the_calendar_survives_a_restart(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/sub/calendar.db"
            first = Calendar(path)
            first.add(*("组会", datetime(2026, 12, 23, 10), 60))
            first.close()
            again = Calendar(path)
            self.assertEqual(again.find("组会", TODAY)[0].start.hour, 10)
            again.close()


class Tools(IsolatedAsyncioTestCase):
    def test_calls_are_checked(self):
        name, args = check(call("add_event", title=" 组会 ", time="三点", evil="x"))
        self.assertEqual((name, args), ("add_event", {"title": "组会", "time": "三点"}))
        text = {"function": {"name": "add_event", "arguments": '{"title":"会"}'}}
        self.assertEqual(check(text)[1], {"title": "会"})
        for bad in (
            call("drop_table"),
            call("add_event"),
            call("add_event", title={"a": 1}),
            {"function": {"name": "add_event", "arguments": "{oops"}},
            {"function": None},
            {},
            None,
        ):
            with self.subTest(bad=bad), self.assertRaises(ToolError):
                check(bad)
        self.assertLessEqual(
            len(check(call("add_note", text="长" * 999))[1]["text"]), 60
        )

    def test_calls_are_read_from_text(self):
        one = '{"name": "remove_event", "arguments": {"title": "健身"}}'
        text = f"<tool_call>\n{one}\n</tool_call>\n<tool_call>{one}</tool_call>"
        self.assertEqual([c["name"] for c in read_calls(text)], ["remove_event"] * 2)
        self.assertEqual(read_calls('<tool_call>\n{"name": "'), [])
        self.assertEqual(read_calls('{"name": "now"'), [])

    async def test_reads(self):
        box = toolbox(MEETING, DENTIST)
        text = await box.call("list_events", {"day": "明天"}, "明天有什么安排")
        self.assertIn("两个安排：上午十点到十一点有组会；下午三点到四点有牙医", text)
        self.assertIn("牙医", text)
        text = await box.call("list_events", {"day": "今天"}, "牙医是几点来着")
        self.assertIn("明天下午三点有牙医", text)  # the model made up "今天"
        text = await box.call("find_free", {"day": "明天"}, "明天上午有空吗")
        self.assertIn("组会", text)
        self.assertNotIn("牙医", text)
        text = await box.call("list_events", {"day": "后天"}, "后天呢")
        self.assertIn("没有安排", text)

    async def test_a_change_does_nothing_until_it_is_applied(self):
        box = toolbox(MEETING)
        for name, args in (
            ("add_event", {"title": "面试", "day": "后天", "time": "三点"}),
            ("move_event", {"title": "组会", "time": "下午两点"}),
            ("remove_event", {"title": "组会"}),
        ):
            before = box.calendar._rows()
            change = await box.call(name, args, "")
            self.assertIsInstance(change, Change)
            self.assertEqual(box.calendar._rows(), before)
            box.apply([change])
            self.assertNotEqual(box.calendar._rows(), before)
            box.revert()
            self.assertEqual(box.calendar._rows(), before)
        self.assertIn("没有可以撤销", box.revert())

    async def test_a_batch_is_applied_completely_or_not_at_all(self):
        box = toolbox(MEETING)
        args = {"title": "面试", "day": "后天", "time": "三点"}
        good = await box.call("add_event", args, "")

        def broken():
            raise OSError("disk full")

        with self.assertRaises(OSError):
            box.apply([good, dataclasses.replace(good, run=broken)])
        self.assertEqual([e.title for e in box.calendar._rows()], ["组会"])

    async def test_problems_are_explained_to_the_model(self):
        twice = toolbox(MEETING, ("组会", "2026-12-30T10:00", 60))
        cases = [
            (toolbox(), "add_event", {"title": "会", "day": "明天"}, "几点"),
            (toolbox(), "add_event", {"title": "会", "time": "早上八点"}, "过去"),
            (toolbox(MEETING), "remove_event", {"title": "面试"}, "没有找到"),
            (toolbox(), "move_event", {"title": "面试", "time": "三点"}, "没有找到"),
            (twice, "remove_event", {"title": "组会"}, "哪一个"),
            (toolbox(MEETING), "move_event", {"title": "组会"}, "新的时间"),
        ]
        for box, name, args, hint in cases:
            with self.subTest(name=name, args=args):
                with self.assertRaisesRegex(ToolError, hint):
                    await box.call(name, args, "")

    async def test_a_clash_is_mentioned(self):
        box = toolbox(DENTIST)
        args = {"title": "开会", "day": "明天", "time": "三点半"}
        change = await box.call("add_event", args, "")
        self.assertIn("已经有牙医了", change.ask)

    async def test_a_free_slot_is_chosen_when_the_user_leaves_it_open(self):
        box = toolbox(("午休", "2026-12-24T12:00", 90))
        args = {"title": "写周报", "duration": "一小时"}
        change = await box.call(
            "add_event", args, "周四下午帮我找个空，安排一小时写周报"
        )
        self.assertIn("后天下午一点半", change.ask)

    async def test_effects_come_from_the_library(self):
        box = toolbox()
        box.choose = AsyncMock(return_value="不存在的音效")
        self.assertNotIn("不存在", await box.call("find_effect", {"need": "低沉"}))
        box.choose = AsyncMock(return_value="dark")
        self.assertIn("深渊恶魔", await box.call("find_effect", {"need": "低沉"}))

    async def test_a_slow_tool_is_given_up(self):
        box = toolbox()

        async def slow(*_):
            await asyncio.sleep(60)

        box.choose = slow
        short = dataclasses.replace(vl.settings, tool_timeout=0.02)
        with patch("voice_tools.settings", short):
            result = await vl.execute(box, call("find_effect", need="低沉"), "", set())
        self.assertIn("超时", result[0])

    def test_commands(self):
        box = toolbox(notes=[])
        self.assertEqual(command("记下 买牛奶", box)[1], "已记下，买牛奶。")
        self.assertEqual(command("读一下便签", box)[1], "买牛奶")
        self.assertIn("下午三点十分", command("现在几点了？", box)[1])
        self.assertIsNone(command("明天几点开会", box))
        for text in ("记下 买牛奶", "现在几点", "撤销", "有哪些音效"):
            self.assertTrue(is_command(text))


class Consent(TestCase):
    def test_answers(self):
        cases = {
            "yes": [
                "好的",
                "嗯",
                "对对对",
                "可以的",
                "加上吧",
                "好的，谢谢",
                "确认",
                "OK",
            ],
            "no": ["不用了", "算了", "先别加", "还是算了吧", "取消吧", "不加了"],
            "wrong": ["不对", "错了"],
            "other": [
                "不对，是四点",
                "好的，不过改到四点",
                "明天有什么安排",
                "三点",
                "等等",
            ],
            "unsure": ["听你的", "谢谢", "", "嗯哼"],
        }
        for verdict, texts in cases.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(answer(text, ["add"])[0], verdict)

    def test_a_request_after_the_yes_is_kept(self):
        self.assertEqual(
            answer("好的，再加一个五点的", ["add"]), ("yes", "再加一个五点的")
        )

    def test_cancel_is_ambiguous_when_deleting(self):
        self.assertEqual(answer("取消吧", ["remove"])[0], "other")
        self.assertEqual(answer("嗯，取消吧", ["remove"])[0], "yes")
        self.assertEqual(answer("不取消了", ["remove"])[0], "no")

    def test_long_input_stays_fast(self):
        start = time.monotonic()
        for text in ("对" * 400 + "x", "不" * 400 + "x", "好的" * 200 + "x"):
            answer(text, ["add", "move", "remove"])
        self.assertLess(time.monotonic() - start, 1)


async def collect(events):
    out = [e async for e in events]
    said = "".join(e.text for e in out if isinstance(e, (vl.Say, vl.Ask)))
    return out, said


class Loop(IsolatedAsyncioTestCase):
    async def go(self, box, ask, said, decide=None, **more):
        trace = []
        message = [{"role": "user", "content": said}]
        run = vl.run(ask, box, message, said, trace, decide=decide, **more)
        out, text = await collect(run)
        return out, text, trace

    async def answer(self, *pieces, said="明天下午有什么安排"):
        """What is said when the model puts a lookup into its own words."""
        look = [call("list_events", day="明天")]
        _, text, _ = await self.go(toolbox(DENTIST), model(look, [*pieces]), said)
        return text.removeprefix(FILLERS["list_events"])

    async def test_a_wrong_time_is_replaced_by_what_was_looked_up(self):
        right = "明天下午三点到四点有牙医。没有别的安排。"
        for pieces in (
            ["（平静）你明天下午", "两点", "到四点有牙医哦。", "加油。"],
            ["（平静）明天上午三点有牙医"],
            ["（平静）明天14:00有牙医。"],
        ):
            self.assertEqual(await self.answer(*pieces), "（平静）" + right)
        text = await self.answer("你有个牙医，", "从两点到四点。")
        self.assertEqual(text, "你有个牙医，" + right)

    async def test_right_times_and_own_ideas_are_left_alone(self):
        for text in (
            "（平静）你明天下午三点到四点有牙医哦。",
            "明天有牙医，从三点持续到四点。",
            "明天15:00有牙医。",
            "明天下午有牙医，建议两点半出门。",
            "明天只有牙医，会有一点累。",
        ):
            self.assertEqual(await self.answer(*text), text)
        said = "明天五点有空吗"
        self.assertEqual(await self.answer("五点有空。", said=said), "五点有空。")

    async def test_a_wrong_time_does_not_stop_a_requested_change(self):
        add = call("add_event", title="取快递", day="明天", time="五点")
        box, look = toolbox(DENTIST), [call("list_events", day="明天")]
        ask = model(look, ["你两点有牙医。", add])
        out, text, _ = await self.go(box, ask, "明天五点有空就加个取快递")
        self.assertIsInstance(out[-1], vl.Ask)
        self.assertNotIn("两点", text)

    async def test_looks_up_then_changes_then_asks(self):
        box = toolbox(DENTIST)
        ask = model(
            [call("list_events", day="明天")],
            [call("add_event", title="取快递", day="明天", time="五点")],
        )
        out, text, trace = await self.go(box, ask, "明天五点有空就加个取快递")
        self.assertIsInstance(out[-1], vl.Ask)
        self.assertEqual(text, "我看一下日程。明天下午五点，加上取快递，对吗？")
        self.assertTrue(next(e for e in out if isinstance(e, vl.Say)).filler)
        self.assertEqual([m["role"] for m in trace], ["assistant", "tool"] * 2)
        self.assertIn("牙医", trace[1]["content"])
        self.assertEqual(len(ask.seen[1][0]), 3)  # the result went back to the model
        self.assertEqual(len(box.calendar._rows()), 1)

    async def test_a_failed_call_goes_back_to_the_model(self):
        ask = model([call("remove_event", title="面试")], ["没有找到面试。"])
        out, text, trace = await self.go(toolbox(MEETING), ask, "删掉面试")
        self.assertIn("失败", trace[1]["content"])
        self.assertIn("组会", trace[1]["content"])
        self.assertEqual(text, "没有找到面试。")

    async def test_claims_without_a_change_are_never_spoken(self):
        for claim in (
            "已经帮你安排好了。",
            "好的，已为您添加明天的会议。",
            "我帮你加上了。",
            "我会在五点提醒你。",
        ):
            decide = AsyncMock(
                return_value=[
                    call("add_event", title="会", day="明天", time="三点")["function"]
                ]
            )
            with self.subTest(claim=claim):
                ask = model(list(claim))
                box = toolbox()
                with patch.object(box, "personal", lambda _: False):
                    out, text, _ = await self.go(box, ask, "明天三点加个会", decide)
                self.assertNotIn("安排好", text)
                self.assertNotIn("添加", text)
                self.assertNotIn("提醒", text)
                self.assertIsInstance(out[-1], vl.Ask)

    async def test_a_claim_the_model_insists_on_ends_in_an_apology(self):
        decide = AsyncMock(return_value=[])
        ask = model(["已经帮你安排好了。"], ["已经帮你安排好了。"])
        box = toolbox()
        with patch.object(box, "personal", lambda _: False):
            _, text, _ = await self.go(box, ask, "随便说说", decide)
        self.assertIn("没有办成", text)

    async def test_offering_help_is_allowed(self):
        decide = AsyncMock(return_value=[])
        ask = model(["你好，我可以帮你安排日程。"], ["你好，我可以帮你安排日程。"])
        _, text, _ = await self.go(toolbox(), ask, "你能做什么", decide)
        self.assertEqual(text, "你好，我可以帮你安排日程。")

    async def test_a_question_about_the_users_day_is_not_answered_from_imagination(
        self,
    ):
        decide = AsyncMock(return_value=[call("list_events", day="明天")["function"]])
        ask = model(["上午十点有组会。"])  # asked only after the calendar was read
        _, text, _ = await self.go(toolbox(MEETING), ask, "明天有什么安排", decide)
        self.assertEqual(text, "我看一下日程。上午十点有组会。")

    async def test_general_talk_streams_without_delay(self):
        decide = AsyncMock(side_effect=AssertionError)
        ask = model(["天空", "是蓝色的，", "因为散射。"])
        out, text, _ = await self.go(toolbox(), ask, "天空为什么是蓝的", decide)
        self.assertEqual([e.text for e in out], ["天空", "是蓝色的，", "因为散射。"])

    async def test_a_call_written_as_text_is_recognised(self):
        for text in (
            'leton\n{"name": "list_events", "arguments": {"day": "明天"}}\n</tool_call>',
            '<tool_call>{"name": "list_events", "arguments": {"day": "明天"}}',
        ):
            ask = model(list(text), ["有组会。"])
            _, said, _ = await self.go(toolbox(MEETING), ask, "明天")
            self.assertEqual(said, "我看一下日程。有组会。")

    async def test_steps_are_limited_and_repeats_refused(self):
        same = [call("list_events", day="明天")]
        ask = model(*[same] * 4, ["就这些。"])
        _, text, trace = await self.go(toolbox(), ask, "明天")
        self.assertTrue(text.endswith("就这些。"))
        self.assertIsNone(ask.seen[-1][1])  # the last step gets no tools
        self.assertIn("已经查过", trace[-1]["content"])

    async def test_closing_the_loop_stops_the_model(self):
        closed = asyncio.Event()

        async def ask(messages, tools=None):
            try:
                yield "天"
                await asyncio.sleep(60)
            finally:
                closed.set()

        events = vl.run(ask, toolbox(), [], "讲故事", [])
        self.assertEqual((await anext(events)).text, "天")
        waiting = asyncio.create_task(anext(events))
        await asyncio.sleep(0)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        self.assertTrue(closed.is_set())


class Dialogue(IsolatedAsyncioTestCase):
    """Whole exchanges through ``Agent``, without audio."""

    def agent(self, box, *steps, judge=None):
        self.ask = model(*steps)
        return vl.Agent(box, self.ask, judge, clock=lambda: self.now)

    def setUp(self):
        self.now = 0.0
        self.add = call("add_event", title="面试", day="后天", time="三点")

    async def test_yes_makes_the_change(self):
        box = toolbox()
        agent = self.agent(box, [self.add])
        _, text = await collect(agent.reply("后天三点加个面试", [], []))
        self.assertEqual(text, "后天下午三点，加上面试，对吗？")
        trace = []
        out, text = await collect(agent.reply("好的", [], trace))
        self.assertEqual(text, "好，加上了。")
        self.assertEqual(out[0], vl.Settled(True))
        self.assertEqual(box.calendar._rows()[0].title, "面试")
        self.assertIn("已执行", trace[-1]["content"])
        self.assertIsNone(agent.asking)

    async def test_anything_but_yes_changes_nothing(self):
        for reply in ("不用了", "不对", "随便"):
            box = toolbox()
            agent = self.agent(box, [self.add], ["你说呢？"])
            await collect(agent.reply("后天三点加个面试", [], []))
            out, _ = await collect(agent.reply(reply, [], []))
            self.assertIn(vl.Settled(False), out)
            self.assertEqual(box.calendar._rows(), [])

    async def test_a_correction_asks_again_without_the_model(self):
        box = toolbox()
        agent = self.agent(box, [self.add])
        await collect(agent.reply("后天三点加个面试", [], []))
        _, text = await collect(agent.reply("不对，是四点", [], []))
        self.assertEqual(text, "后天下午四点，加上面试，对吗？")
        await collect(agent.reply("对", [], []))
        self.assertEqual(box.calendar._rows()[0].start.hour, 16)
        self.assertEqual(len(self.ask.seen), 1)

    async def test_a_further_request_follows_the_yes(self):
        box = toolbox()
        more = call("add_event", title="健身", day="后天", time="五点")
        agent = self.agent(box, [self.add], [more])
        await collect(agent.reply("后天三点加个面试", [], []))
        out, text = await collect(agent.reply("好的，再加一个五点的健身", [], []))
        self.assertEqual(text, "好，加上了。后天下午五点，加上健身，对吗？")
        self.assertEqual(len(box.calendar._rows()), 1)

    async def test_an_old_question_expires(self):
        box = toolbox()
        agent = self.agent(box, [self.add], ["嗯？"])
        await collect(agent.reply("后天三点加个面试", [], []))
        self.now += vl.settings.confirm_timeout + 1
        await collect(agent.reply("好的", [], []))
        self.assertEqual(box.calendar._rows(), [])

    async def test_a_yes_to_an_unheard_question_repeats_it(self):
        box = toolbox()
        agent = self.agent(box, [self.add])
        await collect(agent.reply("后天三点加个面试", [], []))
        agent.heard = False
        _, text = await collect(agent.reply("好的", [], []))
        self.assertEqual(text, "后天下午三点，加上面试，对吗？")
        self.assertEqual(box.calendar._rows(), [])
        await collect(agent.reply("好的", [], []))
        self.assertEqual(len(box.calendar._rows()), 1)

    async def test_a_storage_failure_is_reported(self):
        box = toolbox()
        agent = self.agent(box, [self.add])
        await collect(agent.reply("后天三点加个面试", [], []))
        with patch.object(box, "apply", side_effect=OSError):
            out, text = await collect(agent.reply("好的", [], []))
        self.assertIn("没有保存成功", text)
        self.assertNotIn(vl.Settled(True), out)

    async def test_an_unclear_answer_is_judged_and_a_failed_judge_means_no(self):
        for judge, count in (
            (AsyncMock(return_value="yes"), 1),
            (AsyncMock(return_value="other"), 0),
            (AsyncMock(side_effect=OSError), 0),
        ):
            box = toolbox()
            agent = self.agent(box, [self.add], ["好。"], judge=judge)
            await collect(agent.reply("后天三点加个面试", [], []))
            await collect(agent.reply("听你的", [], []))
            self.assertEqual(len(box.calendar._rows()), count)


class Memory(TestCase):
    def test_whole_turns_are_dropped(self):
        history = History(3, 60)
        for i in range(5):
            trace = [{"role": "assistant", "content": "", "tool_calls": []}]
            trace.append({"role": "tool", "content": "结果"})
            user = {"role": "user", "content": f"问{i}"}
            history.extend([user, *trace, {"role": "assistant", "content": f"答{i}"}])
        self.assertEqual(history[0]["content"], "问2")
        self.assertEqual(history.last_said(), "答4")
        history.extend([{"role": "user", "content": "长" * 80}])
        self.assertEqual(len(history), 1)

    def test_fillers_are_not_remembered_and_changes_always_are(self):
        playback = Playback({"role": "user", "content": "问"})
        playback.sent("我看一下。", 1, filler=True)
        playback.sent("有组会。", 1)
        playback.ack(0)
        history = History(5, 999)
        playback.commit(history)
        self.assertEqual(len(history), 0)
        playback.trace.append({"role": "tool", "content": "已执行"})
        playback.acted = True
        playback.commit(history)  # cut off before "好，加上了" was heard
        self.assertEqual([m["role"] for m in history], ["user", "tool"])
        playback.ack(1)
        playback.commit(history)
        self.assertEqual(history[-1]["content"], "有组会。")


class Sink:
    def __init__(self):
        self.messages = []

    async def send_json(self, m):
        self.messages.append(m)

    def types(self):
        return [m["type"] for m in self.messages]


class Conversation(IsolatedAsyncioTestCase):
    """The session: what speech means while a question is open."""

    def setUp(self):
        calendar = patch.object(va.runtime, "_calendar", Calendar(":memory:"))
        speech = patch.object(va.runtime, "speech")
        calendar.start()
        self.addCleanup(calendar.stop)
        fake = speech.start()
        self.addCleanup(speech.stop)
        fake.synthesize.return_value = (16000, bytes(64000))  # two seconds
        fake.backend = "CPU"
        self.session = va.Session(Sink())
        self.session.box.clock = lambda: NOW

    @property
    def events(self):
        return [e.title for e in va.runtime.calendar._rows()]

    async def ask_to_add(self):
        step = [call("add_event", title="面试", day="后天", time="三点")]
        with patch.object(va.runtime, "ask", model(step)):
            await self.session.reply("后天三点加个面试")
        self.assertIn("confirm", self.session.ws.types())
        self.assertIsNotNone(self.session.pending)

    async def speak(self, text):
        """Speech over the assistant, as ``feed`` hands it over."""
        self.session.probing = True
        with patch.object(self.session, "recognize", AsyncMock(return_value=text)):
            await self.session.finish_speech(bytes(10))
        await asyncio.sleep(0.05)

    async def test_yes_at_the_end_of_the_question_confirms(self):
        await self.ask_to_add()
        self.session.speech_at = self.session.pending.ends_at - 0.5
        await self.speak("好的。")
        self.assertEqual(self.events, ["面试"])
        settled = [m for m in self.session.ws.messages if m["type"] == "settled"]
        self.assertTrue(settled[0]["done"])
        said = "".join(m["content"] for m in self.session.history)
        self.assertIn("对吗", said)  # all of the question is remembered

    async def test_yes_before_the_question_was_heard_only_means_go_on(self):
        await self.ask_to_add()
        self.session.speech_at = time.monotonic()  # the question has just begun
        await self.speak("好的。")
        self.assertEqual(self.events, [])
        self.assertEqual(self.session.ws.types()[-1], "resume")
        self.assertIsNotNone(self.session.agent.asking)

    async def test_no_counts_at_any_time(self):
        await self.ask_to_add()
        self.session.speech_at = time.monotonic()
        await self.speak("不用了。")
        self.assertEqual(self.events, [])
        self.assertIsNone(self.session.agent.asking)

    async def test_stop_drops_the_question(self):
        await self.ask_to_add()
        await self.speak("停一下。")
        self.assertIsNone(self.session.agent.asking)
        with patch.object(va.runtime, "ask", model(["好。"])):
            await self.session.reply("好的")
        self.assertEqual(self.events, [])

    async def test_a_change_is_remembered_when_its_report_is_cut_off(self):
        await self.ask_to_add()
        await self.session.begin("识别中")
        self.session.agent.heard = True
        await self.session.reply("好的")
        self.assertEqual(self.events, ["面试"])
        await self.session.begin("聆听中")  # nothing of the answer was played
        self.assertIn("已执行", self.session.history[-1]["content"])

    async def test_an_interruption_cancels_a_running_tool(self):
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def slow(*_):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        step = [call("find_effect", need="低沉")]
        with (
            patch.object(va.runtime, "ask", model(step)),
            patch.object(va.runtime, "choose_effect", slow),
        ):
            self.session.spawn(self.session.reply("推荐一个低沉的音效"))
            await asyncio.wait_for(started.wait(), 20)
            await self.session.begin("聆听中")
            await asyncio.wait_for(cancelled.wait(), 1)

    async def test_typed_yes_counts_because_the_question_is_on_screen(self):
        await self.ask_to_add()
        self.session.detector = type("D", (), {"reset": lambda _: None})()
        await self.session.command({"type": "text", "text": "确认"})
        await asyncio.sleep(0.05)
        self.assertEqual(self.events, ["面试"])

    async def test_a_reminder_is_spoken_once_and_waits_for_silence(self):
        va.runtime.calendar.add("吃药", NOW - timedelta(seconds=20), 10)
        fast = dataclasses.replace(va.settings, remind_every=0.01)
        with (
            patch.object(va, "settings", fast),
            patch.object(va.runtime, "reminded", set()),
        ):
            self.session.speaking = True
            task = asyncio.create_task(self.session.remind())
            await asyncio.sleep(0.05)
            self.assertNotIn("delta", self.session.ws.types())
            self.session.speaking = False
            await asyncio.sleep(0.1)
            self.session.pending = None
            await asyncio.sleep(0.05)
            task.cancel()
        said = [m["text"] for m in self.session.ws.messages if m["type"] == "delta"]
        self.assertEqual(said, ["提醒一下，现在下午三点零九分，吃药。"])
