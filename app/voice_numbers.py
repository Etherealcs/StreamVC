"""Numbers in Chinese, both ways, and how to read digits in a sentence aloud."""

import re

PLAIN = "零一二三四五六七八九"
DIGITS = {c: i for i, c in enumerate(PLAIN)} | {"两": 2, "〇": 0}


def number(text):
    """``"25"``, ``"二十五"`` or ``"两"`` as an int; None when it is not a number."""
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total = unit = 0
    for c in text:
        if c in DIGITS:
            unit = DIGITS[c]
        elif c == "十":
            total, unit = total + (unit or 1) * 10, 0
        elif c == "百":
            total, unit = total + (unit or 1) * 100, 0
        else:
            return None
    return total + unit


def numeral(n, measure=False):
    """A non-negative int below 10**12 in Chinese. ``measure``: 2 is read 两."""
    if n == 2 and measure:
        return "两"
    for size, unit in ((10**8, "亿"), (10**4, "万")):
        if n >= size:
            high, low = divmod(n, size)
            gap = "零" if 0 < low < size // 10 else ""
            return numeral(high, True) + unit + gap + (numeral(low) if low else "")
    if n < 10:
        return PLAIN[n]
    out, gap = "", False
    for size, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        digit, n = divmod(n, size)
        if digit:
            out += ("零" if gap and out else "") + PLAIN[digit] + unit
            gap = False
        elif out:
            gap = True
    return out[1:] if out.startswith("一十") else out


def one_by_one(digits):
    return "".join(PLAIN[int(d)] for d in digits)


_MEASURE = "个点位次天周种条件只张块杯遍场份层台把名句段本首节小分秒倍米岁"
_RULES = [
    # 2026-12-22, 2026年
    (
        r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)",
        lambda m: f"{one_by_one(m[1])}年{numeral(int(m[2]))}月{numeral(int(m[3]))}日",
    ),
    (r"(?<!\d)([12]\d{3})(?=年)", lambda m: one_by_one(m[1])),
    # 15:30
    (r"(?<!\d)([01]?\d|2[0-4])[:：]([0-5]\d)(?!\d)", lambda m: _clock(m[1], m[2])),
    # 3.5%, 3.5
    (r"(\d+(?:\.\d+)?)\s*[%％]", lambda m: "百分之" + m[1]),
    (
        r"(?<![\d.])(\d{1,12})\.(\d+)(?![\d.])",
        lambda m: f"{numeral(int(m[1]))}点{one_by_one(m[2])}",
    ),
    # 3-5个, 10~20
    (r"(?<=\d)\s*[-~～—–]\s*(?=\d)", lambda m: "到"),
    # 1,000,000
    (r"(?<=\d),(?=\d{3}(?!\d))", lambda m: ""),
    (rf"(?<!\d)2(?=[{_MEASURE}])", lambda m: "两"),
    (r"\d+", lambda m: _whole(m[0])),
]


def _clock(hour, minute):
    text = numeral(int(hour), True) + "点"
    if minute == "00":
        return text
    if minute == "30":
        return text + "半"
    return text + ("零" if minute[0] == "0" else "") + numeral(int(minute)) + "分"


def _whole(digits):
    """A plain number; long or zero-led ones (codes, phone numbers) digit by digit."""
    if len(digits) > 8 or (digits[0] == "0" and len(digits) > 1):
        return one_by_one(digits)
    return numeral(int(digits))


def spell(text):
    """``text`` with every number written the way it is read in Chinese."""
    for pattern, how in _RULES:
        text = re.sub(pattern, how, text)
    return text
