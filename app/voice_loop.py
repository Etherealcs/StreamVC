"""The agent loop: let the model look things up, step by step, until it can answer.

The loop itself never changes the user's data. A read runs at once and its result goes
back to the model; a change ends the loop with an ``Ask`` and waits for a spoken yes.
Everything here can be cancelled at any ``await``, which is how an interruption stops it.
"""

import asyncio
import json
import logging
import re
import time
from contextlib import aclosing
from dataclasses import dataclass

from voice_calendar import clocks, mentions
from voice_config import settings
from voice_intent import answer
from voice_numbers import numeral
from voice_tools import (
    _CALL,
    FILLERS,
    REPLY,
    TOOLS,
    Change,
    ToolError,
    check,
    command,
    read_calls,
    schema,
)

log = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Say:
    """Words for the user. ``filler`` only bridges a wait and is not remembered. ``mood``
    is given for fixed sentences; the model marks its own with tags (voice_moods)."""

    text: str
    filler: bool = False
    mood: str = ""


@dataclass(frozen=True)
class Used:
    """A tool was used; shown on the page."""

    label: str
    args: str
    ok: bool


@dataclass(frozen=True)
class Ask:
    """Changes that need the user's consent, and the question to ask."""

    changes: tuple
    text: str
    calls: tuple = ()  # the model's calls behind them, for the conversation memory


@dataclass(frozen=True)
class Settled:
    """The pending question was answered; ``done`` tells whether the changes were made."""

    done: bool


def question(changes, dropped=0):
    """The spoken question for one or several pending changes."""
    if len(changes) == 1:
        text = changes[0].ask + (
            "，确定吗？" if changes[0].kind == "remove" else "，对吗？"
        )
    else:
        items = "；".join(c.ask for c in changes)
        text = f"一共{numeral(len(changes), True)}项。{items}。都对吗？"
    return ("有一项信息不够，先不处理。" if dropped else "") + text


async def execute(box, call, said, seen):
    """Run one call. Returns ``(result, name, args, ok)``; a failure becomes text the
    model can react to, so one bad call never ends the turn."""
    name, args = (call.get("function") or {}).get("name") or "", {}
    try:
        name, args = check(call)
        key = name + json.dumps(args, ensure_ascii=False, sort_keys=True)
        if key in seen:
            raise ToolError("已经查过了，请直接根据上面的结果回答")
        seen.add(key)
        return await box.call(name, args, said), name, args, True
    except ToolError as exc:
        return f"失败：{exc}", name, args, False
    except (asyncio.TimeoutError, TimeoutError):
        return "失败：查询超时，请告诉用户稍后再试", name, args, False
    except Exception:
        log.exception("tool %s failed", name)
        return "失败：工具出错，请如实告诉用户没有成功", name, args, False


_CHINESE = re.compile(r"[\u4e00-\u9fff]")
# Words that may begin a claim of having done something, and the claim itself.
_MAYBE = re.compile("已|[帮为给替][你您]|好了|上了|提醒|查|看")
_CLAIM = re.compile(
    "已经?(?:成功)?[帮为给替][你您]|"
    "[帮为给替][你您].{0,24}?(?:安排|添加|加|删除|删|取消|改|调整|记录|记|设置|预约|预定|约)"
    "(?:好|上|到|在|下来|下|掉|成)?了|"
    "已经?(?:成功)?.{0,20}?(?:安排好|添加|加上|加到|加入|删除|删掉|取消|改到|改成|"
    "调整[到为]|记录|记下|设置|预约|预定|约好)|"
    "(?:安排|添加|设置|预约|删除|记录|调整)(?:好|成功|上|进去|完)了|我会.{0,16}提醒[你您]"
)
_PROMISE = re.compile(
    "我(?:来|会|就|先|这就|可以|可以先)?[帮为给替][你您].{0,16}"
    "(?:加|安排|添加|删|取消|改|记|设置|预约)|"
    "查询(?:一下|中|了|你|您|今天|明天)|(?:让我|我来|我先|我去|先)(?:查|看)"
)
_STOP = re.compile("[。！？!?；;\\n]")


class Idle(Exception):
    """The model talks about acting ("已经加好了", "我查一下") without calling a tool."""


async def tidy(stream, guard=()):
    """Model output with written-out tool calls recognised and false claims stopped.

    Text passes straight through. It is held back only while it could still turn into a
    tool call (no Chinese yet, or an opening brace) or into one of the ``guard`` patterns,
    and then no longer than to the end of the sentence.
    """
    held, sentence = "", ""
    async for delta in stream:
        if not isinstance(delta, str):
            if held.strip() and _CHINESE.search(held):
                yield held
            held = ""
            if delta is FREE:
                guard = guard[:1]
            yield delta
            continue
        held += delta
        while held:
            stop = _STOP.search(held)
            part = held[: stop.end()] if stop else held
            if "{" in held or "<" in held or not _CHINESE.search(sentence + held):
                break
            whole = sentence + part
            if guard and _MAYBE.search(whole):
                if any(p.search(whole) for p in guard):
                    raise Idle(whole)
                if not stop:
                    break
            yield part
            held = held[len(part) :]
            sentence = "" if stop else whole
    if calls := read_calls(held):
        before = held.split("{")[0].split("<")[0]
        if _CHINESE.search(before):
            yield before
        for call in calls:
            yield {"function": call}
    elif _CALL.search(held):
        raise Idle(held)  # a broken tool call; never read it out
    elif held.strip():
        if any(p.search(sentence + held) for p in guard):
            raise Idle(sentence + held)
        yield held


async def fresh(stream, spoken):
    """``stream`` without a beginning that repeats what was already said."""
    async for delta in stream:
        if spoken and isinstance(delta, str):
            if spoken.startswith(delta):
                spoken = spoken[len(delta) :]
                continue
            if delta.startswith(spoken):
                delta = delta[len(spoken) :]
            spoken = ""
            if not delta:
                continue
        yield delta


_CLAUSE = re.compile("[，。！？；,!?;\\n]")
_MOOD = re.compile("（[^（）]{1,4}）")
# A time in such words is the model's own idea, not a statement about the calendar.
_ADVICE = re.compile(
    "建议|可以|不如|要不|或者|提前|之前|以前|[点半]前|左右|大概|差不多|出发|出门"
)
LOOKUPS = ("list_events", "find_free")


class Facts:
    """The calendar entries looked up in this turn, to check an answer against."""

    def __init__(self, said, trace):
        self.found = [
            m["content"]
            for m in trace
            if m.get("tool_name") in LOOKUPS and not m["content"].startswith("失败")
        ]
        self.times = clocks(said) + [t for text in self.found for t in clocks(text)]

    def deny(self, clause):
        """Whether a clause gives a time that neither the calendar nor the user named."""
        if not self.found or _ADVICE.search(clause):
            return False
        return any(
            not any(
                time == known if sure and certain else (time - known) % 720 == 0
                for known, certain in self.times
            )
            for time, sure in clocks(clause)
        )

    def __str__(self):
        parts = "。".join(self.found).split("。")
        return "。".join(p for p in parts if p and "add_event" not in p) + "。"


async def faithful(stream, facts):
    """``stream`` with its times checked. A 7B model repeats "三点" as "两点" now and then.
    At the first wrong one the rest is dropped and the result of the lookup read out.

    Clauses are held until they are complete, which costs nothing: that is also what the
    voice waits for.
    """
    if not facts.found:
        async for delta in stream:
            yield delta
        return
    held, wrong, called, mood = "", False, False, ""
    async for delta in stream:
        if not isinstance(delta, str):
            if held and not facts.deny(held):
                yield held
            held, called = "", called or isinstance(delta, dict)
            yield delta
            continue
        if wrong:
            continue
        held += delta
        while end := _CLAUSE.search(held):
            clause, held = held[: end.end()], held[end.end() :]
            if facts.deny(clause):
                wrong, mood = True, clause
                break
            yield clause
    if not wrong and held:
        wrong, mood = facts.deny(held), held
        if not wrong:
            yield held
    if wrong and not called:
        log.info("answer gave a wrong time, reading out the lookup instead")
        tag = _MOOD.match(mood)
        yield (tag[0] if tag else "") + str(facts)


async def choose(decide, messages, tools):
    """The step bound to act: tool calls, or none for "just answer" and on failure."""
    if not decide or not tools:
        return []
    try:
        calls = await decide(messages, tools)
        return [{"function": c} for c in calls if c["name"] != REPLY]
    except Exception as exc:
        log.warning("deciding step failed: %s", type(exc).__name__)
        return []


def styled(messages):
    """``messages`` with the way of talking the user wishes for, when an answer is due.

    It goes with the latest message, not among the rules: there the 7B model kept to it in
    12 of 24 answers, here in 23. Steps that choose a tool do not see it: with it, one of
    two requested events was sometimes forgotten.
    """
    wish = settings.persona
    at = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "user"),
        None,
    )
    if not wish or at is None:
        return messages
    looked_up = at < len(messages) - 1
    more = "。查到的时间、事项和有没有空，都要照实说清楚" if looked_up else ""
    said = {
        **messages[at],
        "content": f"{messages[at]['content']}（说话方式：{wish}{more}）",
    }
    return [*messages[:at], said, *messages[at + 1 :]]


FREE = object()  # in a step's output: no tool is needed, so just answer


async def begin(ask, decide, messages, tools, act, opening=""):
    """One model step. With ``act`` it chooses tools first and talks only without any.
    ``opening`` begins the spoken answer for the model."""
    if act:
        calls = await choose(decide, messages, tools)
        for call in calls:
            yield call
        if calls:
            return
        yield FREE
    begun = (opening,) if opening else ()
    async with aclosing(ask(styled(messages), tools, *begun)) as stream:
        async for delta in stream:
            yield delta


def must_act(box, said):
    """Whether to choose a tool before saying anything: questions about the user's own
    day must not be answered from imagination, and requested changes must be made."""
    return box.personal(said) or box.wants_change(said)


async def run(
    ask, box, messages, said, trace, first=None, acted=False, decide=None, opening=""
):
    """Yield ``Say``, ``Used`` and at most one final ``Ask``.

    ``ask(messages, tools)`` streams model output and ``decide(messages, tools)`` is the
    step that is bound to act. ``trace`` receives the tool messages of this turn, for the
    conversation memory. ``first`` is an already running first step (see ``begin``).
    ``acted``: something was changed this turn, so the model may say so.
    """
    spoke, seen = False, set()
    guard = () if acted else (_CLAIM, _PROMISE)
    again = ""  # words of an abandoned step the user already heard
    asked = messages[-1]["content"] if messages else said  # may tell the present time
    act = decide is not None and not acted and must_act(box, said)
    for step in range(settings.tool_steps + 1):
        # Out of steps: ask once more without tools, so there is always an answer.
        tools = schema() if step < settings.tool_steps else None
        text, calls = "", []
        known = [*messages, *trace]
        stream = first or begin(ask, decide, known, tools, act and tools, opening)
        first = None
        try:
            async with aclosing(stream):  # an abandoned step must free the model
                checked = faithful(tidy(stream, guard), Facts(asked, trace))
                async for delta in fresh(checked, again):
                    if delta is FREE:
                        act, guard = False, guard[:1]
                    elif isinstance(delta, str):
                        text += delta
                        spoke = spoke or bool(delta.strip())
                        yield Say(delta)
                    else:
                        calls.append(delta)
        except Idle:
            log.info("agent talked instead of acting (step %d)", step)
            calls = await choose(decide, known, tools)
            if not calls and guard[1:]:
                # It needs no tool after all, so it may offer help, but not claim results.
                act, guard, again = False, guard[:1], text
                continue
            if not calls:
                break
        if not calls or tools is None:
            return
        calls = calls[: settings.tool_calls]
        # Without the words said on the way: next to text, the model server's template
        # would leave the calls out.
        trace.append({"role": "assistant", "content": "", "tool_calls": calls})
        names = [(c.get("function") or {}).get("name") for c in calls]
        if not spoke and (
            words := next((FILLERS[n] for n in names if n in FILLERS), "")
        ):
            spoke = True
            yield Say(words, filler=True, mood="calm")
        # Something is to be changed: looking it up is not the end of it.
        changed = any(n == "add_note" or n in TOOLS and TOOLS[n].change for n in names)
        act = act and not changed and box.wants_change(said)
        changes, behind, dropped = [], [], 0
        for call in calls:
            result, name, args, ok = await execute(box, call, said, seen)
            if isinstance(result, Change):
                changes.append(result)
                behind.append(call)
                result = "已准备好，正在请用户确认，还没有执行"
            elif not ok and name in TOOLS and TOOLS[name].change:
                dropped += 1
            if ok and name == "add_note":
                guard = ()  # this one takes effect at once, so it may be reported
            label = TOOLS[name].label if name in TOOLS else "未知工具"
            trace.append(
                {"role": "tool", "content": result, "tool_name": name or "unknown"}
            )
            yield Used(label, "，".join(args.values()), ok)
        if changes:
            text = question(changes, dropped)
            yield Ask(tuple(changes), text, tuple(behind))
            return
    yield Say("抱歉，这件事我没有办成，请换个说法再试一次。", mood="sorry")


DONE = {"add": "加上了", "move": "改好了", "remove": "删掉了"}
LEFT = {"add": "先不加", "move": "先不改", "remove": "先不删"}


class Agent:
    """One session's agent: the loop plus the question that is waiting for an answer."""

    def __init__(
        self, box, ask, judge=None, decide=None, clock=time.monotonic, opening=str
    ):
        self.box, self.ask, self.clock = box, ask, clock
        self.judge, self.decide = judge, decide
        self.opening = opening  # how the model has to begin what it says, see ``begin``
        self.waiting = None
        self.heard = True  # False when the question was cut off before its end
        self.since = 0.0

    @property
    def asking(self):
        """The question still open to an answer, or None."""
        if self.waiting and self.clock() - self.since > settings.confirm_timeout:
            self.waiting = None
        return self.waiting

    def open(self, asked):
        """Start waiting for the answer to a question."""
        self.waiting, self.since, self.heard = asked, self.clock(), True

    def drop(self):
        self.waiting = None

    def prompt(self, said, history):
        """The messages for a new user message. The varying facts go last, which leaves
        the prefix unchanged and lets the model server reuse it."""
        before = next(
            (m["content"] for m in reversed(history) if m["role"] == "user"), ""
        )
        named = mentions(before, self.box.clock().date())
        self.box.day_before = named[0][0].isoformat() if len(named) == 1 else None
        content = said + self.box.context(said)
        return [*history, {"role": "user", "content": content}]

    def start(self, said, history):
        """The first model step for a message, to run ahead of time. No side effects."""
        act = must_act(self.box, said)
        messages = self.prompt(said, history)
        return begin(self.ask, self.decide, messages, schema(), act, self.opening())

    async def consent(self, text, asked):
        """``(verdict, rest)`` for a reply. Unclear ones go to the model, whose yes counts
        only for short replies without a correction (see ``voice_intent.answer``)."""
        verdict, rest = answer(text, [c.kind for c in asked.changes])
        if verdict != "unsure":
            return verdict, rest
        try:
            verdict = await self.judge(asked.text, text) if self.judge else "other"
        except Exception as exc:
            log.warning("consent check failed: %s", type(exc).__name__)
            verdict = "other"
        return verdict if verdict in ("yes", "no") else "other", ""

    async def reply(self, said, history, trace, first=None):
        """Everything to say and do for one user message, as ``Say``/``Used``/``Ask``/
        ``Settled`` events. ``first`` is a speculative first model step, if any."""
        asked, self.box.draft = self.asking, ()
        acted = False
        if asked:
            verdict, rest = await self.consent(said, asked)
            self.waiting = None
            if verdict == "yes" and not self.heard:
                self.open(asked)  # agreed to something not heard yet: ask again
                yield asked
                return
            kinds = {c.kind for c in asked.changes}
            if verdict == "yes":
                # No await between the change and its record: an interruption either
                # comes before both or after both.
                try:
                    results = self.box.apply(asked.changes)
                except Exception:
                    log.exception("calendar change failed")
                    yield Say("抱歉，没有保存成功，日程没有变。", mood="sorry")
                    return
                calls = [dict(c) for c in asked.calls]
                trace.append({"role": "assistant", "content": "", "tool_calls": calls})
                trace.extend(
                    {"role": "tool", "content": "已执行：" + r} for r in results
                )
                yield Settled(True)
                acted = True
                done = DONE[kinds.pop()] if len(kinds) == 1 else "都处理好了"
                yield Say(f"好，{done}。", mood="happy")
                if not rest:
                    return
            else:
                yield Settled(False)
                if verdict == "no":
                    left = LEFT[kinds.pop()] if len(kinds) == 1 else "先不动"
                    yield Say(f"好，那{left}。", mood="calm")
                    return
                if verdict == "wrong":
                    yield Say("好，先不动。哪里不对，你再说一下。", mood="calm")
                    return
                self.box.draft = asked.changes
                try:
                    fixed = self.box.corrected(asked.changes, said)
                except ToolError:
                    fixed = None  # let the model sort it out with the user
                if fixed:
                    again = Ask((fixed,), question((fixed,)), asked.calls)
                    self.open(again)
                    yield again
                    return
        elif done := command(said, self.box):
            yield Used(done[0], "", True)
            yield Say(done[1])
            return
        messages = self.prompt(said, history)
        async for event in run(
            self.ask,
            self.box,
            messages,
            said,
            trace,
            first,
            acted,
            self.decide,
            self.opening(),
        ):
            if isinstance(event, Ask):
                self.open(event)
            yield event
