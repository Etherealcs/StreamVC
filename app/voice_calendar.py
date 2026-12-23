"""The assistant's local calendar: Chinese dates and times, storage, and how to say them.

The language model passes dates and times on in the user's own words ("下周三", "三点半").
They are resolved here, because a 7B model is unreliable at date arithmetic. Everything
spoken uses Chinese numerals: text with digits would fall back to the slower CPU voice.
"""

import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from voice_numbers import number, numeral

WEEKDAYS = "一二三四五六日"
NUM = r"(\d+|[零〇一二两三四五六七八九十百]+)"
LATE = "下午|傍晚|晚上|夜里|夜晚|今晚|明晚|后晚|晚"
EARLY = "凌晨|清晨|早晨|早上|今早|明早|上午|早"
PART_OF_DAY = f"{EARLY}|中午|{LATE}"
_CLOCK = re.compile(
    rf"(?P<part>{EARLY}|中午|{LATE})?的?\s*"
    r"(?:(?P<h>\d{1,2})[:：](?P<m>\d{2})"
    rf"|(?P<hour>\d{{1,2}}|[零〇一二两三四五六七八九十]{{1,3}})[点點时]"
    rf"(?:钟|整)?(?:(?P<half>半)|(?P<quarter>[一三])刻|过?{NUM}分?)?)"
)
_AFTER = re.compile(
    rf"(?:{NUM}个?(?P<half1>半)?(?:小时|钟头)|(?P<half2>半)个?(?:小时|钟头))?"
    rf"(?:{NUM}分钟)?(?:之后|以后|后)"
)
_LENGTH = re.compile(
    rf"(?:{NUM}个?(?P<half1>半)?(?:小时|钟头)(?P<half3>半)?|(?P<half2>半)个?(?:小时|钟头))?"
    rf"(?:{NUM}分钟?)?"
)
DAY_START, DAY_END = 9 * 60, 21 * 60  # what counts as free time
DEFAULT_MINUTES = 60


def days(text, today):
    """The dates a phrase refers to, as an inclusive ``(first, last)``; None if unclear."""
    text = re.sub(r"\s", "", str(text or ""))
    one = lambda d: (d, d)  # noqa: E731
    if m := re.search(r"(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})", text):
        return _date(int(m[1]), int(m[2]), int(m[3]))
    if m := re.search(rf"{NUM}月{NUM}[日号]?|(?<!\d)(\d{{1,2}})[-/](\d{{1,2}})", text):
        month, day = number(m[1] or m[3]), number(m[2] or m[4])
        found = _date(today.year, month, day)
        if found and found[0] < today - timedelta(days=60):
            found = _date(today.year + 1, month, day)
        return found
    if m := re.search(rf"{NUM}[号日]", text):
        first = _date(today.year, today.month, number(m[1]))
        if first and first[0] >= today:
            return first
        later = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
        return _date(later.year, later.month, number(m[1]))
    if m := re.search(rf"{NUM}天(?:之后|以后|后)|过{NUM}天", text):
        return one(today + timedelta(days=number(m[1] or m[2])))
    if m := re.search(rf"(?:未来|接下来|最近|之后|后面)的?(?:{NUM}天)?", text):
        return today, today + timedelta(days=(number(m[1]) or 7) - 1)
    if m := re.search(
        r"(下下|下|这|本|上)?个?(?:周|星期|礼拜)(末|[一二三四五六日天1-7])?", text
    ):
        monday = today - timedelta(days=today.weekday())
        monday += timedelta(weeks={"下下": 2, "下": 1, "上": -1}.get(m[1], 0))
        if m[2] == "末":
            return monday + timedelta(days=5), monday + timedelta(days=6)
        if not m[2]:
            if not m[1]:
                return None
            sunday = monday + timedelta(days=6)
            return max(monday, today) if m[1] in "这本" else monday, sunday
        name = "日" if m[2] == "天" else m[2]
        index = int(name) - 1 if name.isdigit() else WEEKDAYS.index(name)
        found = monday + timedelta(days=index)
        if not m[1] and found < today:
            found += timedelta(weeks=1)  # a bare weekday means the coming one
        return one(found)
    for word, shift in (
        ("大后", 3),
        ("后天", 2),
        ("后晚", 2),
        ("明", 1),
        ("今", 0),
        ("现在", 0),
        ("昨", -1),
        ("前天", -2),
    ):
        if word in text:
            return one(today + timedelta(days=shift))
    return None


_PHRASE = re.compile(
    r"\d{4}[-/年.]\d{1,2}[-/月.]\d{1,2}[日号]?|"
    rf"{NUM}月{NUM}[日号]?|(?<!\d)\d{{1,2}}[-/]\d{{1,2}}|{NUM}[号日]|"
    rf"{NUM}天(?:之后|以后|后)|过{NUM}天|"
    r"(?:下下|下|这|本|上)个?(?:周|星期|礼拜)(?:末|[一二三四五六日天1-7])?|"
    r"(?:周|星期|礼拜)(?:末|[一二三四五六日天1-7])|"
    r"大后天|后天|后晚|明[天日早晚]|今[天日早晚]|昨[天日晚]|前天"
)
_SHIFT = re.compile(
    rf"(?P<way>推迟|延后|延迟|往后|向后|晚|提前|往前|向前|早)(?:推|挪|延|移|调)?(?:迟|后)?(?:了|个)?"
    rf"(?:(?P<days>\d+|[一两二三四五六七八九十]+)天"
    rf"|(?P<weeks>\d+|[一两二三四五六七八九十]+)?个?(?:周|星期|礼拜)"
    rf"|(?P<span>(?:{NUM}个?半?(?:小时|钟头)半?|半个?(?:小时|钟头))?(?:{NUM}分钟?)?))"
)


def mentions(text, today):
    """The different days a sentence names."""
    found = (days(m[0], today) for m in _PHRASE.finditer(str(text or "")))
    return list(dict.fromkeys(f for f in found if f))


def grounded(text, said, today):
    """``days(text)``, unless the model left the day out or got it wrong: when its wording
    is not the user's and the user named exactly one day, that day counts."""
    named = mentions(said, today)
    if len(named) == 1 and (not text or str(text) not in said):
        return named[0]
    return days(text, today)


_FIX = re.compile(
    r"不对|不是|错了|说错了|应该是|应该|还是|改成|改到|改为|改在|换成|换到|换在|挪到|放到|放在|"
    r"时间|日期|那天|那|就|是|在|到|[吧了呢啊呀的嘛哦]|[\W_]"
)


def correction(said, today):
    """Whether a reply only names another day or time: "不对，是下周四", "改成六点吧"."""
    rest = _CLOCK.sub("", _PHRASE.sub("", str(said or "")))
    named = mentions(said, today) or _CLOCK.search(said) or shift(said)
    return bool(named) and not _FIX.sub("", _SHIFT.sub("", rest))


def shift(said):
    """The change asked for by "推迟一个小时" or "往前挪两天", or None."""
    m = _SHIFT.search(str(said or ""))
    if not m:
        return None
    back = m["way"] in ("提前", "往前", "向前", "早")
    if m["days"]:
        delta = timedelta(days=number(m["days"]))
    elif m["span"]:
        delta = timedelta(minutes=length(m["span"], 0))
    elif re.search("周|星期|礼拜", m[0]):
        delta = timedelta(weeks=number(m["weeks"]) or 1)
    else:
        return None
    return (-delta if back else delta) if delta else None


def _date(year, month, day):
    try:
        found = date(year, month, day)
    except (TypeError, ValueError):
        return None
    return found, found


def _minutes(m, hint=""):
    """Minutes since midnight for one clock expression, and whether am/pm was guessed."""
    hour = number(m["h"] or m["hour"])
    minute = number(m["m"]) or 0
    if m["half"]:
        minute = 30
    elif m["quarter"]:
        minute = {"一": 15, "三": 45}[m["quarter"]]
    elif not m["h"]:
        minute = number(m[m.re.groups]) or 0
    if hour is None or hour > 24 or minute > 59:
        return None
    part = m["part"]
    if not part and hour <= 12:
        # The model sometimes drops "晚上"; take it from what the user actually said.
        for other in _CLOCK.finditer(hint):
            same = (number(other["h"] or other["hour"]) or 0) % 12 == hour % 12
            if other["part"] and same:
                part = other["part"]
    guessed = not part and 1 <= hour <= 11
    if part and re.fullmatch(LATE, part) and hour <= 12:
        hour = hour % 12 + 12 if hour != 12 or part == "下午" else 24
    elif part == "中午" and hour < 6:
        hour += 12
    elif part == "凌晨" and hour == 12:
        hour = 0
    elif guessed and hour <= 6:
        hour += 12  # nobody means three in the morning without saying so
    return hour * 60 + minute, guessed


def clock(text, hint=""):
    """Minutes since midnight for "三点半", "15:00" or "晚上八点"; None if there is no hour."""
    m = _CLOCK.search(str(text or ""))
    found = _minutes(m, hint) if m else None
    if found is None:
        return 12 * 60 if re.fullmatch("中午|正午", str(text or "").strip()) else None
    return found[0]


def clocks(text):
    """Every clock time in a text: ``(minutes since midnight, whether it is sure)``. Not
    sure is "三点", which may be meant for the night as well. "有一点累" is none."""
    found = []
    for m in _CLOCK.finditer(text):
        near = text[max(0, m.start() - 1) : m.start()] + text[m.end() : m.end() + 1]
        if m[0] == "一点" and not re.search("[从到是在]", near):
            continue
        if parsed := _minutes(m):
            found.append((parsed[0], bool(m["part"] or m["h"])))
    return found


def moment(day, time, now, hint=""):
    """The datetime of a spoken day and time, or a sentence saying what is missing."""
    time = str(time or "")
    if m := _AFTER.search(time):
        minutes = _length(m)
        if minutes:
            return (now + timedelta(minutes=minutes)).replace(second=0, microsecond=0)
    found = grounded(day, hint, now.date()) or days(time, now.date())
    if not day and not found:
        found = (now.date(), now.date())
    if not found:
        return "没听懂是哪一天"
    if found[0] != found[1]:
        return "日期不够具体，需要问用户是哪一天"
    m = _CLOCK.search(time)
    parsed = _minutes(m, hint) if m else None
    if parsed is None:
        if not re.search("中午|正午", f"{time}{day}{hint}"):
            return "用户没有说几点，需要问用户时间"
        parsed = 12 * 60, False
    minutes, guessed = parsed
    start = datetime.combine(found[0], datetime.min.time())
    when = start + timedelta(minutes=minutes)
    later = when + timedelta(hours=12)
    if guessed and when <= now < later and later.date() == when.date():
        return later  # "八点" said in the afternoon is tonight
    return when


def _length(m):
    groups = m.groupdict()
    numbers = [g for g in m.groups() if g and g not in ("半",)]
    hours = 0
    if "时" in m[0] or "钟头" in m[0]:
        if groups.get("half2"):
            hours = 0.5
        else:
            hours = number(numbers.pop(0)) or 0
            hours += 0.5 if groups.get("half1") or groups.get("half3") else 0
    return int(hours * 60) + (number(numbers[0]) or 0 if numbers else 0)


def length(value, default=DEFAULT_MINUTES):
    """A duration in minutes from ``90``, ``"90"``, ``"一个半小时"``; clamped to a day."""
    if isinstance(value, bool) or value in (None, ""):
        return default
    if isinstance(value, (int, float)):
        minutes = int(value)
    elif str(value).strip().isdigit():
        minutes = int(str(value))
    else:
        m = _LENGTH.search(str(value))
        minutes = _length(m) if m and m[0] else 0
    return min(minutes, 24 * 60) if minutes > 0 else default


def say_day(day, today):
    near = {0: "今天", 1: "明天", 2: "后天", -1: "昨天"}.get((day - today).days)
    if near:
        return near
    week = "星期" + WEEKDAYS[day.weekday()]
    monday = today - timedelta(days=today.weekday())
    weeks = (day - monday).days // 7
    if weeks in (0, 1) and day > today:
        return ("这" if weeks == 0 else "下") + "周" + WEEKDAYS[day.weekday()]
    # A date a few weeks ahead needs no year, even across New Year.
    far = day.year == today.year + 1 and (day - today).days > 90
    year = "明年" if far else ""
    return f"{year}{numeral(day.month)}月{numeral(day.day)}号{week}"


def say_time(when):
    hour, minute = when.hour, when.minute
    part = next(
        name
        for limit, name in (
            (6, "凌晨"),
            (9, "早上"),
            (12, "上午"),
            (13, "中午"),
            (18, "下午"),
            (24, "晚上"),
        )
        if hour < limit
    )
    shown = hour - 12 if hour > 12 else hour
    tail = {0: "", 30: "半"}.get(minute)
    if tail is None:
        tail = ("零" if minute < 10 else "") + numeral(minute) + "分"
    return f"{part}{numeral(shown, True)}点{tail}"


def say_span(start, end):
    """ "下午三点到四点". The part of the day is said once: the less a small model has to
    leave out when it repeats this, the fewer mistakes it makes."""
    part = re.match(PART_OF_DAY, say_time(start))[0]
    return f"{say_time(start)}到{say_time(end).removeprefix(part)}"


def say_length(minutes):
    hours, rest = divmod(minutes, 60)
    if not hours:
        return numeral(rest) + "分钟"
    half = rest == 30
    text = numeral(hours, True) + ("个半小时" if half else "个小时")
    return text + (numeral(rest) + "分钟" if rest and not half else "")


@dataclass(frozen=True)
class Event:
    id: int
    title: str
    start: datetime
    minutes: int

    @property
    def end(self):
        return self.start + timedelta(minutes=self.minutes)


class Calendar:
    """Events in one SQLite file. Every change is a single transaction."""

    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        # WAL keeps a commit in the millisecond range, so it can run on the event loop.
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY, title TEXT NOT NULL,"
                "start TEXT NOT NULL, minutes INTEGER NOT NULL)"
            )

    def close(self):
        self.db.close()

    def _rows(self, where="", args=()):
        rows = self.db.execute(
            f"SELECT id, title, start, minutes FROM events {where} ORDER BY start, id",
            args,
        )
        return [Event(i, t, datetime.fromisoformat(s), m) for i, t, s, m in rows]

    def between(self, first, last):
        """Events starting on the days ``first`` to ``last``, both included."""
        end = last + timedelta(days=1)
        return self._rows(
            "WHERE start >= ? AND start < ?",
            (f"{first.isoformat()}T00:00", f"{end.isoformat()}T00:00"),
        )

    def clashes(self, start, minutes, ignore=None):
        end = start + timedelta(minutes=minutes)
        near = self.between(start.date() - timedelta(days=1), end.date())
        return [e for e in near if e.id != ignore and e.start < end and e.end > start]

    def add(self, title, start, minutes, id=None):
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO events (id, title, start, minutes) VALUES (?, ?, ?, ?)",
                (id, title, start.isoformat(timespec="minutes"), minutes),
            )
        return Event(cursor.lastrowid, title, start, minutes)

    def move(self, event, start, minutes):
        with self.db:
            self.db.execute(
                "UPDATE events SET start = ?, minutes = ? WHERE id = ?",
                (start.isoformat(timespec="minutes"), minutes, event.id),
            )
        return Event(event.id, event.title, start, minutes)

    def remove(self, event):
        with self.db:
            self.db.execute("DELETE FROM events WHERE id = ?", (event.id,))

    def find(self, title, today, on=None):
        """Coming events whose title matches what the user called them, best first."""
        first, last = on or (today, today + timedelta(days=366))
        wanted = _plain(title)
        scored = []
        for event in self.between(first, last):
            name = _plain(event.title)
            if not wanted:
                score = 0.5 if on else 0
            elif wanted == name:
                score = 2
            elif wanted in name or name in wanted:
                score = 1
            else:
                common = len(set(wanted) & set(name)) / len(set(wanted) | set(name))
                score = common if common >= 0.5 else 0
            if score:
                scored.append((-score, event.start, event))
        best = sorted(scored, key=lambda s: s[:2])
        return [e for s, _, e in best if s == best[0][0]]

    def free(self, day, now, minutes=30, window=(DAY_START, DAY_END)):
        """Gaps of at least ``minutes`` inside ``window``, not in the past."""
        start = datetime.combine(day, datetime.min.time())
        at, end = (start + timedelta(minutes=m) for m in window)
        if day == now.date():
            soon = now + timedelta(minutes=30 - now.minute % 30)
            at = max(at, soon.replace(second=0, microsecond=0))
        gaps = []
        for event in self.between(day, day):
            stop = min(event.start, end)
            if stop - at >= timedelta(minutes=minutes):
                gaps.append((at, stop))
            at = max(at, event.end)
        if end - at >= timedelta(minutes=minutes):
            gaps.append((at, end))
        return gaps


def _plain(title):
    text = re.sub(r"[\W_]|一下|一个|那个|这个", "", str(title or ""))
    return re.sub(r"的?(?:日程|安排|事情|活动)$", "", text).lower()
