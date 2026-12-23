"""What the assistant can do, and the checks between the model and the user's data.

The model only names a tool and passes arguments in the user's words. Everything else
happens here: arguments are checked and resolved, a read returns a sentence, and a change
to the calendar becomes a ``Change`` that runs only after the user has said yes to it.
"""

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from voice_calendar import (
    PART_OF_DAY,
    clock,
    correction,
    grounded,
    length,
    mentions,
    moment,
    say_day,
    say_length,
    say_span,
    say_time,
    shift,
)
from voice_config import settings
from voice_numbers import numeral

DAY = {
    "type": "string",
    "description": "日期，照抄用户原话，如 明天、下周三、这周末、12月25号。没说就不填",
}
TIME = {
    "type": "string",
    "description": "时间，照抄用户原话，如 下午三点半、两小时后",
}
TITLE = {"type": "string", "description": "事项名称，用用户的原词，如 组会、体检、开会"}


@dataclass(frozen=True)
class Tool:
    description: str
    label: str  # shown on the page
    params: dict = field(default_factory=dict)
    required: tuple = ()
    change: bool = False  # alters the calendar, so it needs the user's spoken consent


TOOLS = {
    "list_events": Tool(
        "查询日程：某天或某段日期有什么安排，或某件事在什么时候",
        "查询日程",
        {"day": DAY, "title": {"type": "string", "description": "只查某件事时填"}},
    ),
    "find_free": Tool("查询某天有哪些空闲时间", "查询空闲时间", {"day": DAY}, ("day",)),
    "add_event": Tool(
        "新增一个日程",
        "新增日程",
        {
            "title": TITLE,
            "day": DAY,
            "time": TIME,
            "duration": {"type": "string", "description": "时长，用户说了才填"},
        },
        ("title",),
        True,
    ),
    "move_event": Tool(
        "把已有日程改到新的日期或时间",
        "修改日程",
        {
            "title": TITLE,
            "day": {**DAY, "description": "新的日期，不变就不填"},
            "time": {**TIME, "description": "新的时间，照抄用户原话，不变就不填"},
        },
        ("title",),
        True,
    ),
    "remove_event": Tool(
        "删除或取消已有日程",
        "删除日程",
        {"title": TITLE, "day": {**DAY, "description": "日程所在日期，没说就不填"}},
        ("title",),
        True,
    ),
    "add_note": Tool(
        "把用户要记的内容写进便签",
        "写入便签",
        {"text": {"type": "string", "description": "要记的内容"}},
        ("text",),
    ),
    "read_notes": Tool("读取便签", "读取便签"),
    "find_effect": Tool(
        "为用户挑选变声音效，或列出全部音效",
        "检索音效",
        {"need": {"type": "string", "description": "想要的效果，如 低沉、可爱"}},
    ),
}
PARTS = {
    "上午": (8 * 60, 12 * 60),
    "下午": (12 * 60, 18 * 60),
    "晚上": (18 * 60, 23 * 60),
}
_ANYTIME = re.compile("找.{0,4}(?:空|时间)|有空的?时候|空的?时候|随便|都行|你定|你看着")
_PERSONAL = re.compile(
    "安排|日程|行程|有空|空闲|没空|空档|忙|有事|什么事|啥事|提醒|便签|笔记|记一?下|记录|记住|音效|声音|"
    "取消|删|推迟|提前|延后|往后|往前|改到|改成|换到|挪|[帮给]我(?:约|加|订|定|找)|约[了个好]"
)
_WANTS = re.compile(
    "(?:加|安排|约|订|定|记|写|添|排)(?:上|进|一?个|一?下|到|在|半|两|[一二三四五六]个?小时)|"
    "帮我(?:约|加|订|定|安排|取消|删|改|挪)|取消|删|推迟|提前|往[后前]|改[到成]|换到|挪|提醒我"
)
_NOW = re.compile(
    "现在|几点|多久|时间|还有多|到了?没|几号|日期|今年|哪年|哪天|节日|(?:星期|周|礼拜)几"
)
REPLY = "reply"  # what the model answers when it needs no tool
_CALL = re.compile(r'\{\s*"name"')
# Said while a lookup runs, so the line does not go quiet.
FILLERS = {
    "list_events": "我看一下日程。",
    "find_free": "我看看哪些时间有空。",
    "find_effect": "我找一下合适的音效。",
}


def schema():
    """The tool definitions as sent to the model."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": tool.description,
                "parameters": {
                    "type": "object",
                    "properties": tool.params,
                    "required": list(tool.required),
                },
            },
        }
        for name, tool in TOOLS.items()
    ]


def read_calls(text):
    """The calls in model output of the form ``{"name": …, "arguments": …}``, in order.
    Whatever is not a complete call is ignored."""
    found, at = [], 0
    while m := _CALL.search(text, at):
        try:
            value, at = json.JSONDecoder().raw_decode(text, m.start())
        except ValueError:
            break
        given = value.get("arguments")
        given = (
            given if isinstance(given, dict) else {}
        )  # else it could not be sent back
        found.append({"name": str(value.get("name") or ""), "arguments": given})
    return found


class ToolError(ValueError):
    """The call cannot be carried out; the message tells the model what to do about it."""


@dataclass(frozen=True)
class Change:
    """A checked calendar change that is waiting for the user's yes."""

    kind: str  # add, move or remove
    title: str
    ask: str  # what is about to happen, as said to the user
    done: str
    card: dict
    run: object = field(repr=False)
    plan: tuple = ()  # (kind, title or event, start, duration), in case it is corrected


def check(delta):
    """``(name, arguments)`` of a model tool call, or ``ToolError``."""
    fn = delta.get("function") if isinstance(delta, dict) else None
    fn = fn if isinstance(fn, dict) else {}
    name, args = fn.get("name"), fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if name not in TOOLS:
        raise ToolError("没有这个工具，请直接回答用户")
    if not isinstance(args, dict):
        raise ToolError("参数格式不对")
    tool, clean = TOOLS[name], {}
    for key, value in args.items():
        if key not in tool.params:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str):
            raise ToolError(f"参数 {key} 应为文字")
        if value.strip():
            clean[key] = value.strip()[: settings.tool_arg_chars]
    if missing := [k for k in tool.required if k not in clean]:
        names = {"title": "事项", "day": "日期", "time": "几点", "text": "内容"}
        lacking = "、".join(names.get(k, k) for k in missing)
        raise ToolError(f"还缺少{lacking}，请问用户，不要自己编")
    return name, clean


class Toolbox:
    """The tools bound to one session: its notes, its undo and the shared calendar."""

    def __init__(self, calendar, notes, choose=None, clock=datetime.now):
        self._calendar, self.notes = calendar, notes
        self.choose, self.clock = choose, clock
        self.undo = None
        self.draft = ()  # changes the user wanted differently, for one more turn
        self.day_before = None  # the day named in the previous user message

    def personal(self, said):
        """Whether a message may concern the user's own calendar, notes or the effects."""
        today = self.clock().date()
        if _PERSONAL.search(said) or mentions(said, today) or clock(said) is not None:
            return True
        coming = self.calendar.between(today, today + timedelta(days=60))
        return any(e.title in said for e in coming)

    def wants_change(self, said):
        """Whether a message asks for something to be added, moved or removed."""
        return bool(_WANTS.search(said))

    def context(self, said):
        """The date and time, appended to a message that may ask about them."""
        if not _NOW.search(said):
            return ""
        now = self.clock()
        week = "一二三四五六日"[now.weekday()]
        return f"（现在是{now.year}年{now.month}月{now.day}日星期{week}，{now:%H:%M}）"

    @property
    def calendar(self):
        """Opened on first use when given as a function."""
        return self._calendar() if callable(self._calendar) else self._calendar

    async def call(self, name, args, said=""):
        """Run a read and return a sentence, or prepare a change and return a ``Change``.

        ``said`` is what the user actually said, used to resolve am or pm.
        """
        run = getattr(self, "_" + name)
        found = run(args, said)
        if asyncio.iscoroutine(found):
            found = await asyncio.wait_for(found, settings.tool_timeout)
        return found

    def _range(self, text, said=""):
        found = grounded(text, said, self.clock().date())
        if not found:
            raise ToolError("没听懂是哪一天，请问用户")
        first, last = found
        return first, min(last, first + timedelta(days=31))

    def _list_events(self, args, said):
        today = self.clock().date()
        title = args.get("title") if not args.get("day") else None
        if not mentions(said, today):  # "牙医是几点来着": look for it, whatever the day
            coming = self.calendar.between(today, today + timedelta(days=60))
            title = next((e.title for e in coming if e.title in said), title)
        if title:
            events = self.calendar.find(title, today)
            if events:
                return "；".join(
                    f"{self._when(e.start)}有{e.title}" for e in events[:4]
                )
        first, last = self._range(args.get("day") or "这周", said)
        events = self.calendar.between(first, last)
        if first == last:
            name = say_day(first, today)
        else:
            name = f"{say_day(first, today)}到{say_day(last, today)}"
        if not events:
            return f"{name}没有安排"
        if first == last:
            items = [f"{say_span(e.start, e.end)}有{e.title}" for e in events[:8]]
        else:
            items = [f"{self._when(e.start)}有{e.title}" for e in events[:8]]
        if len(items) == 1:
            return (name if first == last else "") + items[0] + "。没有别的安排"
        count = numeral(len(events), True)
        return f"{name}有{count}个安排：{'；'.join(items)}。没有别的安排"

    def _find_free(self, args, said):
        now = self.clock()
        first, last = self._range(args["day"], said)
        part, window = next(
            ((p, w) for p, w in PARTS.items() if p in said), ("", (9 * 60, 21 * 60))
        )
        out = []
        for i in range(min((last - first).days, 6) + 1):
            day = first + timedelta(days=i)
            name = say_day(day, now.date()) + part
            begin = datetime.combine(day, datetime.min.time())
            start, end = (begin + timedelta(minutes=m) for m in window)
            busy = [e for e in self.calendar.between(day, day) if e.start < end]
            busy = [e for e in busy if e.end > start]
            gaps = self.calendar.free(day, now, window=window)
            taken = "、".join(
                f"{say_span(e.start, e.end)}有{e.title}" for e in busy[:5]
            )
            spans = "、".join(say_span(a, b) for a, b in gaps[:5])
            if not gaps:
                out.append(f"{name}没有空" + (f"，{taken}" if taken else ""))
            elif not busy:
                out.append(f"{name}都有空")
            else:
                out.append(f"{name}{taken}；其他时间有空：{spans}")
        if _ANYTIME.search(said):
            out.append("如果用户是要安排事情，现在就调用 add_event，不用再问几点")
        return "。".join(out)

    def _add_event(self, args, said):
        now = self.clock()
        if shift(said) and self.calendar.find(args["title"], now.date()):
            return self._move_event(args, said)  # "牙医提前半小时" is not a new event
        day, time = args.get("day"), args.get("time")
        if not day and not mentions(said, now.date()):
            day = (
                self.day_before
            )  # "几点？" "四点": the day was said one message earlier
        if not clock(time, said) and _ANYTIME.search(said):
            start = self._first_gap(day, said, length(args.get("duration")))
        else:
            start = moment(day, time, now, said)
        if isinstance(start, str):
            raise ToolError(start)
        return self._adding(args["title"], start, args.get("duration"))

    def _first_gap(self, day, said, minutes):
        """The first free time on the day the user named, for "帮我找个空"."""
        now = self.clock()
        first, last = self._range(day or "今天", said)
        window = next((w for p, w in PARTS.items() if p in said), (9 * 60, 21 * 60))
        for i in range(min((last - first).days, 13) + 1):
            on = first + timedelta(days=i)
            if gaps := self.calendar.free(on, now, minutes, window):
                return gaps[0][0]
        return "那段时间没有空闲，请问用户换到什么时候"

    def _adding(self, title, start, duration=None):
        if start < self.clock() - timedelta(minutes=5):
            raise ToolError(f"{self._when(start)}已经过去了，请和用户确认时间")
        minutes = length(duration)
        clash = self.calendar.clashes(start, minutes)
        when = self._when(start)
        lasting = "，" + say_length(minutes) if duration else ""
        ask = f"{when}，加上{title}{lasting}"
        if clash:
            ask = f"{when}已经有{clash[0].title}了，还要加上{title}"

        def run():
            event = self.calendar.add(title, start, minutes)
            return lambda: self.calendar.remove(event)

        card = {"kind": "add", "title": title, "when": when, "minutes": minutes}
        done = f"{when}的{title}已加入日程"
        plan = ("add", title, start, duration)
        return Change("add", title, ask, done, card, run, plan)

    def _drafted(self, title):
        adds = [c for c in self.draft if c.kind == "add"]
        same = [c for c in adds if c.title in title or title in c.title]
        if same and not self.calendar.find(title, self.clock().date()):
            return same[0]
        return None

    def corrected(self, changes, said):
        """The same single change at the day or time the user just gave, or None when the
        reply says anything beyond that."""
        plan = changes[0].plan if len(changes) == 1 else ()
        if not plan or not correction(said, self.clock().date()):
            return None
        kind, target, old, duration = plan
        named = mentions(said, self.clock().date())
        args = {"time": said if clock(said) is not None else ""}
        if named:
            args["day"] = named[0][0].isoformat()
        start = self._new_time(args, old, said)
        if kind == "add":
            return self._adding(target, start, duration)
        return self._moving(target, start)

    def _new_time(self, args, old, said):
        """Where an event at ``old`` goes. "推迟一个小时" counts from the event, not now."""
        if delta := shift(said):
            return old + delta
        if not args.get("day") and not args.get("time"):
            raise ToolError("还缺少新的时间，请问用户改到什么时候")
        day = args.get("day") or old.date().isoformat()
        time = args.get("time") or old.strftime("%H:%M")
        start = moment(day, time, self.clock(), said)
        if isinstance(start, str):
            raise ToolError(start)
        if args.get("time") and not re.search(PART_OF_DAY, said):
            # "改到七点" for something in the evening means seven in the evening.
            other = start + timedelta(hours=12 if start.hour < 12 else -12)

            def far(when):
                return abs(when.hour * 60 + when.minute - old.hour * 60 - old.minute)

            if other.hour >= 6 and far(other) < far(start):
                return other
        return start

    def _pick(self, args, on=None):
        today = self.clock().date()
        found = self.calendar.find(args["title"], today, on)
        if not found:
            near = self.calendar.between(*(on or (today, today + timedelta(days=30))))
            names = "、".join(e.title for e in near[:5])
            hint = f"，现有的是：{names}" if names else "，日程是空的"
            raise ToolError(f"没有找到叫{args['title']}的日程{hint}")
        if len(found) > 1:
            names = "；".join(f"{self._when(e.start)}的{e.title}" for e in found[:4])
            raise ToolError(
                f"有{numeral(len(found), True)}个匹配：{names}。请问用户是哪一个"
            )
        return found[0]

    def _move_event(self, args, said):
        draft = self._drafted(args["title"])
        if draft:  # corrects an addition that was only proposed, not made
            _, title, old, duration = draft.plan
            return self._adding(title, self._new_time(args, old, said), duration)
        event = self._pick(args)
        return self._moving(event, self._new_time(args, event.start, said))

    def _moving(self, event, start):
        now = self.clock()
        if start < now - timedelta(minutes=5):
            raise ToolError(f"{self._when(start)}已经过去了，请和用户确认时间")
        old, when = self._when(event.start), self._when(start)
        clash = self.calendar.clashes(start, event.minutes, ignore=event.id)
        ask = f"{event.title}从{old}改到{when}"
        if clash:
            ask += f"，不过那时候有{clash[0].title}"

        def run():
            self.calendar.move(event, start, event.minutes)
            return lambda: self.calendar.move(event, event.start, event.minutes)

        card = {"kind": "move", "title": event.title, "when": when, "was": old}
        done, plan = f"{event.title}已改到{when}", ("move", event, start, None)
        return Change("move", event.title, ask, done, card, run, plan)

    def _remove_event(self, args, said):
        on = self._range(args["day"], said) if args.get("day") else None
        event = self._pick(args, on)
        when = self._when(event.start)

        def run():
            self.calendar.remove(event)
            back = (event.title, event.start, event.minutes, event.id)
            return lambda: self.calendar.add(*back)

        card = {"kind": "remove", "title": event.title, "when": when}
        ask = f"删掉{when}的{event.title}"
        return Change(
            "remove", event.title, ask, f"{when}的{event.title}已删除", card, run
        )

    def _add_note(self, args, said):
        self.notes.append(args["text"])
        return "已记进便签：" + args["text"]

    def _read_notes(self, args, said):
        return "便签内容：" + "；".join(self.notes) if self.notes else "便签是空的"

    async def _find_effect(self, args, said):
        from sound import EFFECTS

        options = {k: [e.name, e.pitch] for k, e in EFFECTS.items() if k != "clean"}
        key = None
        if args.get("need") and self.choose:
            try:
                key = await self.choose(args["need"], options)
            except (ValueError, KeyError, TypeError, RuntimeError):
                key = None
        if not isinstance(key, str) or key not in options:
            return "可用音效有" + "、".join(name for name, _ in options.values())
        name, tone = options[key]
        steps = numeral(abs(tone), True) + "个半音" if tone else ""
        how = (
            f"音高{'降低' if tone < 0 else '升高'}{steps}" if tone else "保留原来的音高"
        )
        return f"最合适的是{name}，{how}"

    def _when(self, start):
        return say_day(start.date(), self.clock().date()) + say_time(start)

    def apply(self, changes):
        """Make confirmed changes, all or none. Returns what was done, in words."""
        backs = []
        try:
            for change in changes:
                backs.append(change.run())
        except Exception:
            for back in reversed(backs):
                back()
            raise
        self.undo = [c.title for c in changes], backs
        return [c.done for c in changes]

    def revert(self):
        """Take back the last confirmed changes of this session, if there are any."""
        if not self.undo:
            return "没有可以撤销的操作。"
        titles, backs = self.undo
        self.undo = None
        for back in reversed(backs):
            back()
        return "已撤销刚才对" + "、".join(titles) + "的改动。"

    def due(self, within):
        """Events that began in the last ``within`` seconds."""
        now = self.clock()
        since = now - timedelta(seconds=within)
        events = self.calendar.between(since.date(), now.date())
        return [e for e in events if since < e.start <= now]

    def agenda(self, span=7):
        """The coming events for the page."""
        now = self.clock()
        today = now.date()
        return [
            {
                "id": e.id,
                "day": say_day(e.start.date(), today),
                "time": e.start.strftime("%H:%M"),
                "end": e.end.strftime("%H:%M"),
                "title": e.title,
            }
            for e in self.calendar.between(today, today + timedelta(days=span - 1))
            if e.end > now
        ][:20]


_NOTE = re.compile(r"(?:帮我)?(?:记下|记住|记录一下)[，：,: ]*(.+)")
_READ_NOTES = re.compile(r"(?:读一下|查看|朗读|读出)(?:我的)?(?:便签|笔记)")
_TIME = re.compile(r"(?:请问)?(?:现在)?(?:是)?几点钟?了?[呀啊呢]?")
_UNDO = re.compile(r"(?:帮我)?(?:撤销|撤回)(?:一下|刚才的|刚才的操作|上一步)?(?:吧)?")
_LIST_EFFECTS = ("有哪些音效", "查询音效", "列出音效")


def command(text, box):
    """Exact commands answered without the model. ``(label, sentence)`` or None."""
    text = text.strip("。！？?! ")
    if match := _NOTE.fullmatch(text):
        box.notes.append(match[1][:80])
        return "写入便签", "已记下，" + box.notes[-1] + "。"
    if _READ_NOTES.fullmatch(text):
        return "读取便签", "。".join(box.notes) or "当前会话还没有便签。"
    if _TIME.fullmatch(text):
        return "查询时间", f"现在是{say_time(box.clock())}。"
    if _UNDO.fullmatch(text):
        return "撤销操作", box.revert()
    if text in _LIST_EFFECTS:
        from sound import EFFECTS

        names = [e.name for k, e in EFFECTS.items() if k != "clean"]
        return "检索音效", "可用音效有" + "、".join(names) + "。"
    return None


def is_command(text):
    """Whether ``command`` would handle this text; decides without side effects."""
    text = text.strip("。！？?! ")
    patterns = (_NOTE, _READ_NOTES, _TIME, _UNDO)
    return text in _LIST_EFFECTS or any(p.fullmatch(text) for p in patterns)
