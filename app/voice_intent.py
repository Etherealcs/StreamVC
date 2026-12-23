"""Pure text rules for the voice session: segmenting replies and classifying barge-in.

The classifier is deliberately rule based. It only sees a short ASR transcript, so
every branch is explicit and covered by tests. ``uncertain`` exists because two
character transcripts are frequently mis-recognised backchannels.
"""

import re

from voice_numbers import numeral

BACKCHANNEL = re.compile(
    r"(?:嗯+|啊+|呃+|哦+|对+|好的?|是的|没错|知道了|明白了|继续|你继续|然后呢)?"
)
STOP_PHRASES = frozenset(
    {
        "停",
        "停下",
        "暂停",
        "停一下",
        "等一下",
        "别说了",
        "停止",
        "不用说了",
        "先停一下",
    }
)
# A short utterance containing one of these is a real command or question.
SHORT_BUT_REAL = re.compile(
    r"[?？]|谁|哪|吗|呢|几|啥|怎么|为何|重来|重说|再说|换|不|错|等等|慢|快|大声|小声|取消|返回|退出"
)
_WORD = re.compile(r"[\w\u4e00-\u9fff]")
_SENTENCE_END = "。！？!?\n"
_SOFT_BREAK = "，,；;：、"
SOFT_BREAK_MIN = 10  # a comma only splits once the phrase has this many characters
HARD_BREAK_MAX = 24  # never wait for punctuation longer than this


def split(buf, final=False, soft=SOFT_BREAK_MIN, hard=HARD_BREAK_MAX):
    """Cut streamed text into speakable parts. Returns ``(parts, remainder)``."""
    parts = []
    while buf:
        end = next(
            (
                i
                for i, c in enumerate(buf, 1)
                if c in _SENTENCE_END or (i >= soft and c in _SOFT_BREAK) or i >= hard
            ),
            None,
        )
        if end is None and not final:
            break
        part, buf = buf[:end], buf[end:] if end else ""
        if _WORD.search(part):
            parts.append(part)
    return parts, buf


def intent(text):
    """Classify what a transcript means while the assistant is talking.

    Returns ``backchannel`` (keep talking), ``stop`` (cut the output and wait),
    ``uncertain`` (too short to trust, keep talking) or ``interrupt`` (new request).
    """
    value = re.sub(r"[\W_]+", "", text)
    if BACKCHANNEL.fullmatch(value):
        return "backchannel"
    if value in STOP_PHRASES:
        return "stop"
    if len(value) <= 2 and not SHORT_BUT_REAL.search(text):
        return "uncertain"
    return "interrupt"


_NO_OBJECT = re.compile(
    "(?:你|请|麻烦)*(?:能不能|能|可以|可不可以)?(?:先|再)?(?:帮我|给我|替我|我想|我要)*"
    "(?:加|添|找|推荐|讲|说|介绍|查|看|记|订|约|安排|想要|要)(?:一?个|一?下|一?些|讲|说|看)?"
)


def dangling(text):
    """A request that still lacks what it is about: "帮我加一个", "你能不能给我讲讲"."""
    return bool(_NO_OBJECT.fullmatch(re.sub(r"[\W_]+", "", text)))


def guess_key(text):
    """The words alone, to compare a preview with the final transcript.

    The two recognizers write the same speech differently: "下午五点有空的话帮我加" and
    "下午5点有空的话，帮我加。" are the same request.
    """
    words = re.sub(r"[\W_]+", "", text).lower()
    return re.sub(r"\d{1,4}", lambda m: numeral(int(m[0])), words)


def same_ending(a, b):
    """Whether two keys end alike, so that one is as finished as the other."""
    return a == b or (abs(len(a) - len(b)) <= 2 and len(a) > 4 and a[-3:] == b[-3:])


# Answers to "加上组会，对吗？". Only an explicit yes may change the calendar.
_TAIL = "(?:的|了|吧|啊|呀|哦|嘛|呢|哈)*"
_YES = (
    "(?:嗯|是|对|好|行|可以|没错|没问题|没有问题|确认|确定|当然|要|都对|正确|"
    "(?:就)?(?:这样|这么办|这么定)|[Oo][Kk]|{verbs})"
)
_YES_VERBS = {
    "add": "(?:帮我|给我|你)?(?:都|就)?(?:加|添加|记)(?:上|进去|进来)?",
    "move": "(?:帮我|给我|你)?(?:都|就)?(?:改|挪|换)(?:过去|过来)?",
    "remove": "(?:帮我|给我|你)?(?:都|就)?(?:删|删除|去)(?:掉)?",
}
_NO = (
    "(?=.*(?:不|别|算|取消|没))(?:那|就|还是|先|都|算|没有|没|{cancel}"
    f"(?:不|别)(?:用|要|必|需要|行|可以|好|动|{{verbs}})*|{_TAIL[:-1]})+"
)
_NO_VERBS = {"add": "加|添加|记", "move": "改|挪|换", "remove": "删|删除|取消|掉"}
_WRONG = re.compile(f"(?:不对|不是|错|搞错|说错|弄错|听错|不是这个|不是这样){_TAIL}")
_THANKS = re.compile("谢谢你?|麻烦你?了?|辛苦了?")
_MORE = "再|然后|另外|还有|还要|顺便|接着|帮我|给我"
_AGAINST = re.compile("不|别|没|改|换|错|但|可是|等|取消|算了|还是|点|号|周|明天|后天")


def answer(text, kinds):
    """Read a reply to a pending question about changes of these ``kinds``.

    Returns ``(verdict, rest)``. ``yes`` and ``no`` are certain; ``wrong`` means something
    is off but not what; ``other`` is a new request; ``unsure`` needs a closer look.
    ``rest`` is a further request that followed a yes.
    """
    value = _THANKS.sub("", re.sub(r"[\W_]+", "", text))
    verbs = "|".join(_YES_VERBS[k] for k in sorted(set(kinds)))
    yes = f"(?:{_YES.format(verbs=verbs)}{_TAIL})+"
    if "remove" in kinds:  # "嗯，取消吧" agrees, a bare "取消吧" could mean either
        yes += f"(?:(?:帮我|都|就)?取消(?:掉)?{_TAIL})?"
    if not value:
        return "unsure", ""
    if _WRONG.fullmatch(value):
        return "wrong", ""
    # "取消" in reply to "删掉组会，确定吗？" could mean either, so it is left open.
    cancel = "" if "remove" in kinds else "取消|"
    verbs = "|".join(_NO_VERBS[k] for k in sorted(set(kinds)))
    if re.fullmatch(_NO.format(cancel=cancel, verbs=verbs), value):
        return "no", ""
    if re.fullmatch(yes, value):
        return "yes", ""
    if m := re.match(rf"{yes}[\W_]*(?P<rest>(?:{_MORE}).+)", text.strip()):
        return "yes", m["rest"]
    if len(value) > 12 or _AGAINST.search(value):
        return "other", text
    return "unsure", ""
