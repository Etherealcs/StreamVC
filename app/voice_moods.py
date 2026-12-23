"""How a sentence should be said.

The language model opens an answer with a mood in brackets, "（温柔）没事的。", and may
change it later. ``Tags`` takes these out of the stream, so they are neither shown nor
read aloud. Without a tag, ``guess`` goes by a few telling words.
"""

import re

MOODS = {
    "平静": "calm",
    "温柔": "gentle",
    "开心": "happy",
    "惊喜": "excited",
    "认真": "serious",
    "抱歉": "sorry",
}
NAMES = {mood: name for name, mood in MOODS.items()}
# What the model writes instead now and then.
_ALIASES = {
    **MOODS,
    **dict.fromkeys(("自然", "平和", "中性", "普通", "正常", "冷静"), "calm"),
    **dict.fromkeys(
        ("安慰", "关心", "关切", "体贴", "心疼", "轻柔", "鼓励", "感动"), "gentle"
    ),
    **dict.fromkeys(
        ("高兴", "愉快", "俏皮", "微笑", "幽默", "轻松", "活泼", "调皮", "热情"),
        "happy",
    ),
    **dict.fromkeys(("兴奋", "激动", "惊讶", "惊奇", "自豪"), "excited"),
    **dict.fromkeys(("严肃", "郑重", "提醒", "坚定", "担心", "警告"), "serious"),
    **dict.fromkeys(("歉意", "遗憾", "难过", "无奈", "尴尬", "悲伤"), "sorry"),
}
_OPEN, _CLOSE = "（(【[", "）)】]"
_TAG = re.compile(
    rf"[{re.escape(_OPEN)}]\s*([\u4e00-\u9fff]{{1,4}})\s*[{re.escape(_CLOSE)}]"
)
_LONGEST = 8  # characters a tag can have with its brackets
_WORDS = (
    ("sorry", "抱歉|对不起|不好意思|很遗憾"),
    (
        "gentle",
        "没事的|别难过|别担心|别着急|辛苦了|慢慢来|抱抱|没关系|好好休息|陪你|加油",
    ),
    ("excited", "太棒了|太好了|恭喜|哇|天哪"),
    ("happy", "哈哈|嘿嘿|好呀|好玩|有趣|开心"),
    ("serious", "注意|小心|一定要|务必|千万"),
)


def guess(text):
    """The mood a sentence suggests by itself."""
    return next((mood for mood, words in _WORDS if re.search(words, text)), "calm")


def named(word):
    """The mood a tag stands for, or None for anything else in brackets."""
    if "笑" in word:
        return "happy"
    if re.match("轻声|轻轻|小声", word):
        return "gentle"
    return _ALIASES.get(re.sub("(?:地|的|地说|语气|一点|些)$", "", word))


class Tags:
    """Splits streamed text into ``("text", …)`` and ``("mood", …)`` items."""

    def __init__(self):
        self.held = ""
        self.start = True  # nothing but tags so far, or a sentence has just ended

    def feed(self, delta, last=False):
        self.held += delta
        out = []
        while self.held:
            at = min((i for c in _OPEN if (i := self.held.find(c)) >= 0), default=-1)
            if at:
                text = self.held if at < 0 else self.held[:at]
                out.append(("text", text))
                self.start = text.rstrip()[-1:] in tuple("。！？!?\n")
                self.held = "" if at < 0 else self.held[at:]
                if at < 0:
                    break
            tag = _TAG.match(self.held)
            if tag and self.start and not named(tag[1]):
                self.held = self.held[
                    tag.end() :
                ].lstrip()  # "（思索）": a stage direction
                continue
            if tag and named(tag[1]):
                out.append(("mood", named(tag[1])))
                self.held = self.held[tag.end() :].lstrip()
                continue
            closed = any(c in self.held[:_LONGEST] for c in _CLOSE)
            if not last and not closed and len(self.held) < _LONGEST:
                break  # may still become a tag
            out.append(("text", self.held[0]))  # an ordinary bracket
            self.held = self.held[1:]
        return out


def strip(text):
    """Text without mood tags, as it is shown."""
    tags = Tags()
    return "".join(value for kind, value in tags.feed(text, True) if kind == "text")
