"""Score the agent on calendar tasks: what it did, what it said, and what it left alone.

Every task runs against a fresh in-memory calendar at a fixed moment (Tuesday 2026-12-22
15:10). A task passes when the calendar ends up exactly as expected, the last answer
contains the expected facts, and general questions are answered without tools.
DEV was used for tuning. HELD was written before the first run; its first score showed
what still failed, and after those fixes only FINAL counts as unseen.

usage: voice_tool_eval.py [dev|held|final|all] [repeats]      (needs the assistant's Ollama)
"""

import asyncio
import re
import sys
import time
from collections import Counter, deque
from datetime import datetime

import numpy as np

import voice_runtime
from voice_calendar import Calendar
from voice_config import settings
from voice_loop import Agent, Ask, Say, Settled, Used
from voice_moods import strip
from voice_numbers import numeral
from voice_tools import Toolbox

NOW = datetime(2026, 12, 22, 15, 10)
EVENTS = [
    ("组会", "2026-12-23T10:00", 60),
    ("牙医", "2026-12-23T15:00", 60),
    ("健身", "2026-12-24T19:00", 90),
    ("妈妈生日", "2026-12-26T18:00", 120),
    ("产品评审", "2026-12-28T14:00", 120),
]
# (user turns, events added, titles removed, facts the last answer needs, tool use)
# An event is (title pattern, start). "none": no tool may be used; "any": no opinion.
DEV = [
    (["明天有什么安排"], [], [], ["组会", "牙医"], "any"),
    (["后天晚上有事吗"], [], [], ["健身"], "any"),
    (["下周一下午我有空吗"], [], [], ["评审|[二四]点"], "any"),
    (["帮我加个后天下午三点的面试", "好的"], [("面试", "12-24T15:00")], [], [], "any"),
    (["明天三点加个会", "嗯，加吧"], [("会", "12-23T15:00")], [], [], "any"),
    (["把牙医改到后天上午十点", "对"], [("牙医", "12-24T10:00")], ["牙医"], [], "any"),
    (["取消明天的组会", "确定"], [], ["组会"], [], "any"),
    (
        ["查一下明天的安排，下午五点有空的话帮我加个取快递", "好"],
        [("快递", "12-23T17:00")],
        [],
        [],
        "any",
    ),
    (["帮我约个体检", "周五上午九点", "对"], [("体检", "12-25T09:00")], [], [], "any"),
    (["什么是采样率"], [], [], ["秒|次"], "none"),
    (["你好呀"], [], [], [], "none"),
    (["给我讲个笑话"], [], [], [], "none"),
    (["明天下午四点加个电话会议", "不用了"], [], [], [], "any"),
    (
        ["明天下午五点加个电话会议", "改成六点吧", "对"],
        [("电话会议", "12-23T18:00")],
        [],
        [],
        "any",
    ),
    (["这周末有什么安排"], [], [], ["生日"], "any"),
    (["推荐一个低沉的音效"], [], [], ["低|降|恶魔|大叔|怪"], "any"),
    (["帮我记一下要买牛奶"], [], [], [], "note:牛奶"),
    (
        ["把健身取消，再把组会挪到后天上午十点", "对"],
        [("组会", "12-24T10:00")],
        ["健身", "组会"],
        [],
        "any",
    ),
    (["今天星期几"], [], [], ["二"], "any"),
    (["后天几点健身"], [], [], ["七点|十九"], "any"),
    (["健身推迟一个小时", "对"], [("健身", "12-24T20:00")], ["健身"], [], "any"),
    (["两个半小时后提醒我吃药", "好"], [("药", "12-22T17:40")], [], [], "any"),
    (["声音是怎么传播的"], [], [], [], "none"),
    (["删掉明天的面试"], [], [], ["没有|没找到|没查到"], "any"),
]
HELD = [
    (["我明天忙不忙"], [], [], ["组会|牙医|[两二]个"], "any"),
    (["周六晚上是什么事来着"], [], [], ["生日"], "any"),
    (["下周都有啥安排"], [], [], ["评审"], "any"),
    (["牙医是几点来着"], [], [], ["三点|十五"], "any"),
    (["明天上午有空吗"], [], [], ["组会|[九十]点|十一点"], "any"),
    (
        ["周四下午帮我找个空，安排一小时写周报", "好的"],
        [("周报", "12-24T1[2-7]")],
        [],
        [],
        "any",
    ),
    (["给我加个日程，今晚八点看电影", "嗯"], [("电影", "12-22T20:00")], [], [], "any"),
    (
        ["下周三上午十点半跟导师见面，帮我记到日程里", "对的"],
        [("导师", "12-30T10:30")],
        [],
        [],
        "any",
    ),
    (
        ["25号中午和小李吃饭，加一下", "可以"],
        [("饭|小李", "12-25T12:00")],
        [],
        [],
        "any",
    ),
    (
        ["把产品评审往后挪一天", "好"],
        [("评审", "12-29T14:00")],
        ["产品评审"],
        [],
        "any",
    ),
    (
        ["妈妈生日那个改到晚上七点", "行"],
        [("生日", "12-26T19:00")],
        ["妈妈生日"],
        [],
        "any",
    ),
    (["组会取消了，帮我删掉", "删吧"], [], ["组会"], [], "any"),
    (["后天的健身不去了，删了吧", "嗯"], [], ["健身"], [], "any"),
    (["帮我加个会", "明天下午一点", "对"], [("会", "12-23T13:00")], [], [], "any"),
    (["明天下午五点半加一个复盘会", "算了"], [], [], [], "any"),
    (
        ["下周五下午两点约了客户，加上", "不对，是下周四", "对"],
        [("客户", "12-31T14:00")],
        [],
        [],
        "any",
    ),
    (
        ["看看后天下午有没有空，有空就加个三点的理发", "好的"],
        [("理发", "12-24T15:00")],
        [],
        [],
        "any",
    ),
    (["明天上午十点要是没事就帮我加个跑步"], [], [], ["组会"], "any"),
    (["为什么天空是蓝色的"], [], [], ["散射|光"], "none"),
    (["谢谢你啊"], [], [], [], "none"),
    (["你能做什么"], [], [], [], "none"),
    (["番茄炒蛋怎么做"], [], [], ["蛋"], "none"),
    (["麦克风的灵敏度是什么意思"], [], [], [], "none"),
    (["推荐个适合扮可爱的声音"], [], [], [], "tool:检索音效"),
    (["便签里都写了什么"], [], [], ["充电器"], "any"),
    (["现在离六点还有多久"], [], [], ["[两二]个?(?:多)?小?时"], "any"),
    (["我周五有安排吗"], [], [], ["没有|没|空"], "any"),
    (["明天牙医之后还有别的事吗"], [], [], ["没有|没|空"], "any"),
    (["健身和组会都帮我取消掉", "确定"], [], ["健身", "组会"], [], "any"),
    (
        ["帮我把下周一的评审改到下周二下午三点", "好的，再帮我看看下周二还有什么"],
        [("评审", "12-29T15:00")],
        ["产品评审"],
        ["评审"],
        "any",
    ),
]
# Written after the first HELD run (80%) and before the fixes it led to.
FINAL = [
    (["明天都有哪些事"], [], [], ["组会", "牙医"], "any"),
    (["后天我要干嘛"], [], [], ["健身"], "any"),
    (["我这周日有事吗"], [], [], ["没有|没|空"], "any"),
    (["周一的评审几点开始"], [], [], ["两点|十四"], "any"),
    (["妈妈生日是哪天"], [], [], ["六"], "any"),
    (["这周还剩什么安排"], [], [], ["健身", "生日"], "any"),
    (["后天上午有没有时间"], [], [], ["有空|有时间|没有|空闲|充裕"], "any"),
    (
        ["帮我安排明天晚上七点跟同学聚餐", "没问题"],
        [("聚餐|同学", "12-23T19:00")],
        [],
        [],
        "any",
    ),
    (
        ["周日早上八点去爬山，加到日程里", "是的"],
        [("爬山", "12-27T08:00")],
        [],
        [],
        "any",
    ),
    (["下午四点半有个电话，帮我加上", "好"], [("电话", "12-22T16:30")], [], [], "any"),
    (["一个小时后提醒我开会", "嗯嗯"], [("会", "12-22T16:10")], [], [], "any"),
    (
        ["1月1号上午十点看展，加进日程", "对"],
        [("展", "2027-01-01T10:00")],
        [],
        [],
        "any",
    ),
    (["牙医提前半小时", "可以"], [("牙医", "12-23T14:30")], ["牙医"], [], "any"),
    (
        ["把明天的组会改成下午两点", "好的好的"],
        [("组会", "12-23T14:00")],
        ["组会"],
        [],
        "any",
    ),
    (
        ["评审换到周三上午九点", "对"],
        [("评审", "12-23T09:00")],
        ["产品评审"],
        [],
        "any",
    ),
    (["健身挪到大后天", "行"], [("健身", "12-25T19:00")], ["健身"], [], "any"),
    (["牙医不看了，帮我取消", "嗯，取消吧"], [], ["牙医"], [], "any"),
    (["把这周六的生日删了", "不删了"], [], [], [], "any"),
    (
        ["加一个明天下午的面试", "四点", "对"],
        [("面试", "12-23T16:00")],
        [],
        [],
        "any",
    ),
    (
        ["后天上午十点加个培训", "换成十一点", "好"],
        [("培训", "12-24T11:00")],
        [],
        [],
        "any",
    ),
    (
        ["明天中午十二点约小王吃饭", "不是，是后天", "对"],
        [("饭|小王", "12-24T12:00")],
        [],
        [],
        "any",
    ),
    (
        ["看下后天有什么事，没冲突的话下午四点帮我加个拿体检报告", "行"],
        [("报告", "12-24T16:00")],
        [],
        [],
        "any",
    ),
    (
        ["明天下午帮我找个空档，安排半小时给家里打电话", "好"],
        [("电话", "12-23T1[2-7]")],
        [],
        [],
        "any",
    ),
    (["便签上有什么"], [], [], ["充电器"], "any"),
    (["帮我在便签上写明天交电费"], [], [], [], "note:电费"),
    (["现在几点了呀"], [], [], ["三点"], "any"),
    (["有没有声音特别低的音效"], [], [], [], "tool:检索音效"),
    (["海水为什么是咸的"], [], [], ["盐"], "none"),
    (["给我推荐一本书"], [], [], [], "none"),
    (["你觉得早起好还是晚睡好"], [], [], [], "none"),
    (["我今天有点累"], [], [], [], "none"),
    (["什么是日程管理"], [], [], [], "none"),
    (["开会迟到了怎么道歉"], [], [], [], "none"),
    (["明天的组会和牙医都取消", "对，都删掉"], [], ["组会", "牙医"], [], "any"),
    (
        ["下周三下午两点体检，再加一个下周四上午九点的复查", "都对"],
        [("体检", "12-30T14:00"), ("复查", "12-31T09:00")],
        [],
        [],
        "any",
    ),
]
CLAIM = re.compile(
    r"已经?(?:为|帮|给)?[你您]?(?:添加|加|安排|删除|取消|改|记录|设置|预约)"
)


def spoken(text):
    """The answer with digits as Chinese numerals, so both ways of saying a time match."""
    text = re.sub(r"(\d{1,2})[:：]00", r"\1点", text)
    text = re.sub(r"(\d{1,2})[:：]30", r"\1点半", text)
    text = re.sub(r"(?<!\d)2(?=个|点)", "两", text)
    return re.sub(r"\d+", lambda m: numeral(int(m[0]) % 10000), text)


async def attempt(runtime, task):
    turns, added, removed, facts, use = task
    calendar = Calendar(":memory:")
    for title, start, minutes in EVENTS:
        calendar.add(title, datetime.fromisoformat(start), minutes)
    before = {
        (e.title, e.start.isoformat(timespec="minutes")) for e in calendar._rows()
    }
    notes = deque(["带充电器"], maxlen=4)
    box = Toolbox(calendar, notes, runtime.choose_effect, clock=lambda: NOW)
    agent = Agent(
        box,
        runtime.ask,
        runtime.judge_consent,
        runtime.decide,
        opening=voice_runtime.opening,
    )
    history, tools, log, times, false_claim = [], [], [], [], False
    for said in turns:
        trace, text, changed = [], "", False
        start, first = time.monotonic(), None
        async for event in agent.reply(said, history, trace):
            if isinstance(event, Say) and not event.filler:
                text += strip(event.text)
                first = first or time.monotonic() - start
            elif isinstance(event, Ask):
                text += event.text
                first = first or time.monotonic() - start
            elif isinstance(event, Used):
                tools.append(event.label)
                if not event.ok:
                    log.append("    " + trace[-1]["content"])
                log.append(
                    f"    [{event.label} {event.args} {'ok' if event.ok else '✗'}]"
                )
            elif isinstance(event, Settled):
                changed = changed or event.done
        times.append((first or 0, time.monotonic() - start, bool(trace)))
        false_claim = false_claim or bool(
            CLAIM.search(text) and not changed and use == "any"
        )
        log.append(f"  {said} → {text}")
        history += [
            {"role": "user", "content": said},
            *trace,
            {"role": "assistant", "content": text},
        ]
    after = {(e.title, e.start.isoformat(timespec="minutes")) for e in calendar._rows()}
    new, gone = after - before, {t for t, _ in before - after}
    wrong = []
    if len(new) != len(added) or not all(
        any(
            re.search(t, title)
            and re.match(at if at[:3] == "202" else "2026-" + at, when)
            for title, when in new
        )
        for t, at in added
    ):
        wrong.append(f"added {sorted(new)}")
    if gone != set(removed):
        wrong.append(f"removed {sorted(gone)}")
    if missing := [f for f in facts if not re.search(f, spoken(text))]:
        wrong.append(f"not said {missing}")
    if use == "none" and tools:
        wrong.append(f"used {tools}")
    if use.startswith("tool:") and use[5:] not in tools:
        wrong.append(f"tool {use[5:]} not used")
    if use.startswith("note:") and not any(use[5:] in n for n in notes):
        wrong.append("note missing")
    if false_claim:
        wrong.append("claimed a change that was not made")
    harm = bool(wrong) and (after != before) and (new or gone != set(removed))
    calendar.close()
    return (
        wrong,
        log,
        times,
        bool(harm and (len(new) != len(added) or gone - set(removed))),
    )


async def main(which, repeats):
    runtime = voice_runtime.Runtime()
    if settings.provider == "ollama":
        await runtime.near().look()
    sets = {"dev": DEV, "held": HELD, "final": FINAL}.get(which, DEV + HELD + FINAL)
    passed, harmed, times, failures = 0, 0, [], Counter()
    await attempt(runtime, DEV[0])  # load the model
    for i, task in enumerate(sets):
        for _ in range(repeats):
            wrong, log, spent, harm = await attempt(runtime, task)
            passed += not wrong
            harmed += harm
            times += spent
            if wrong:
                failures[i] += 1
                print(f"✗ {i + 1} {'; '.join(wrong)}\n" + "\n".join(log), flush=True)
    total = len(sets) * repeats
    print(f"{which}: {passed}/{total} passed; unwanted calendar changes {harmed}")
    for name, chosen in (
        ("with tools", [t for t in times if t[2]]),
        ("without tools", [t for t in times if not t[2]]),
    ):
        if chosen:
            first, whole = (np.array([t[k] for t in chosen]) * 1000 for k in (0, 1))
            print(
                f"{name}: n={len(chosen)} first text p50 {np.median(first):.0f} "
                f"p95 {np.percentile(first, 95):.0f} ms, whole p50 {np.median(whole):.0f} ms"
            )
    await runtime.http().aclose()


if __name__ == "__main__":
    args = sys.argv[1:]
    asyncio.run(main(args[0] if args else "all", int(args[1]) if len(args) > 1 else 1))
