"""The characters the assistant can appear as. Every voice has one that looks the part.

Models are VRoid sample avatars in ``voice_models/avatars`` (licences: docs/THIRD_PARTY.md).
Some are dressed differently when they are loaded, see static/looks.js. A character whose
model or voice is not installed is not offered: nobody speaks with somebody else's voice.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path

from voice_voices import BASE, catalog, notes

AVATARS = Path(__file__).resolve().parent.parent / "voice_models" / "avatars"


@dataclass(frozen=True)
class Role:
    id: str
    name: str
    style: str  # how it sounds
    file: str  # model name without the extension
    tint: str  # what is behind it; also colours the page
    mouth: float = (
        1.0  # how far the mouth opens: some models are drawn with a small one
    )
    look: dict = field(default_factory=dict)  # what is changed about the model
    smile: float = 1.0  # how much it smiles without a reason
    face: str = ""  # whose portrait it has, if not its own


GLASSES = {"frame": "#5a2c33"}
ROUND = {"frame": "#7b5a2e", "round": True}
ROLES = (
    Role("an", "安", "清亮自然", "AvatarSample_A", "#8fc4ae", 1.5),
    Role("shino", "千驮谷篠", "低沉清冷", "Sendagaya_Shino", "#86a3cc"),
    Role("victoria", "维多利亚", "甜美温柔", "Victoria_Rubin", "#e3a3b8"),
    Role("vita", "Vita", "清澈利落", "Vita", "#5fa9b8"),
    Role("vivi", "Vivi", "元气活泼", "Vivi", "#a3ba6c", smile=2),
    Role("sunny", "小阳", "阳光男生", "Sakurada_Fumiriya", "#f0b95f", smile=5),
    Role(
        "uncle",
        "老周",
        "磁性大叔",
        "Sakurada_Fumiriya",
        "#c49468",
        look={
            "hair": "#4a3a34",
            "brow": "#33261f",
            "eyes": "#7a5232",
            "stubble": "#3c3036",
            "top": "#2c2b30",
            "below": 0.42,  # the vest only, not the white shirt
            "tie": "#6d2330",
        },
    ),
    Role(
        "sister",
        "知夏",
        "知性姐姐",
        "Sendagaya_Shibu",
        "#cf8d86",
        smile=2.5,
        look={
            "hair": "#6b4436",
            "brow": "#5a3a30",
            "eyes": "#7b4a38",
            "top": "#7a3e4c",
            "below": 0.42,
            "tie": "#3b2f4a",
            "glasses": GLASSES,
        },
    ),
    Role("youth", "阿澈", "清冷少年", "HairSample_Male", "#9db4c8", smile=0),
    Role(
        "grandpa",
        "乐大爷",
        "幽默大爷",
        "HairSample_Male",
        "#c9b458",
        smile=4,
        look={
            "hair": "#f3f0ea",
            "dye": True,  # its hair is painted dark, so a tint alone cannot make it white
            "brow": "#d9d5cf",
            "lash": "#6b6266",
            "eyes": "#6b4a30",
            "lines": True,
            "beard": "#f4f1ea",
            "top": "#55694a",
            "glasses": ROUND,
        },
    ),
)
BY_ID = {role.id: role for role in ROLES}


def figure_of(voice):
    """The character a voice belongs to, or None. A voice made with voice_design is a
    character of its own, that looks like the one it was given."""
    own = BY_ID.get(voice.speaker) if voice.expressive else None
    if own:
        return own
    if voice.expressive:
        name, _, style = voice.label.partition(" · ")
        like = BY_ID.get(voice.figure, ROLES[0])
        return replace(
            like, id=voice.id, name=name, style=style or "自定义", face=like.id
        )
    if voice.id == BASE:
        return BY_ID["an"]
    role = BY_ID.get(notes(voice.id).get("role"))
    if voice.converted and not role:  # still has to be somebody one can choose
        like = ROLES[0]
        return replace(
            like, id=voice.id, name=voice.label, style="导入的声音", face=like.id
        )
    return role


def cast():
    """``(character, voice id)`` for every installed character, in the order above."""
    found = {}
    for voice in catalog().values():
        role = figure_of(voice)
        if role and (AVATARS / (role.file + ".vrm")).exists():
            found.setdefault(role.id, (role, voice.id))
    order = {role.id: i for i, role in enumerate(ROLES)}
    return sorted(found.values(), key=lambda pair: order.get(pair[0].id, len(order)))


def describe():
    """What the page needs to list and show the characters."""
    return [
        {
            "id": role.id,
            "name": role.name,
            "style": role.style,
            "voice": voice,
            "tint": role.tint,
            "mouth": role.mouth,
            "look": role.look,
            "smile": role.smile,
            "model": f"/avatar/{role.file}.vrm",
            "portrait": f"/static/cast/{role.face or role.id}.png",
        }
        for role, voice in cast()
    ]


def asset(name):
    """The file behind ``/avatar/<name>``, or None."""
    known = {role.file + ".vrm" for role in ROLES}
    path = AVATARS / name
    return path if name in known and path.exists() else None
