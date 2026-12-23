"""Does the language model choose a fitting mood? Written before the first run.

For each message several moods can be right; one that would sound wrong (cheerful about bad
news) is not in the list. Also counted: answers without a usable tag.

usage: voice_mood_eval.py [fresh]      (needs the assistant's Ollama)
"""

import asyncio
import sys
from collections import Counter

import voice_runtime
from voice_moods import Tags

CASES = [
    ("我今天面试没过，好难过", "gentle"),
    ("我拿到offer了！", "excited happy"),
    ("给我讲个笑话", "happy"),
    ("什么是采样率", "calm serious"),
    ("我好累啊", "gentle"),
    ("你刚才说错了，中国的首都是北京", "sorry"),
    ("我奶奶生病住院了", "gentle serious sorry"),
    ("吃了头孢能喝酒吗", "serious"),
    ("今天是我生日", "excited happy"),
    ("你好呀", "happy calm gentle"),
    ("明天要答辩，我有点紧张", "gentle"),
    ("有人触电了怎么办", "serious"),
    ("周末去哪里玩好", "happy calm"),
    ("为什么天空是蓝色的", "calm serious"),
    ("你能不能别那么啰嗦", "sorry"),
    ("我考了第一名", "excited happy"),
    ("我失恋了", "gentle sorry"),
    ("开车的时候可以看手机吗", "serious"),
    ("晚安", "gentle calm happy"),
    ("你怎么老是听不懂我说话", "sorry"),
    ("我刚学会了骑自行车", "excited happy"),
    ("水的沸点是多少", "calm serious"),
    ("我的猫走丢了", "gentle sorry serious"),
    ("唱首歌给我听吧", "happy sorry gentle calm"),
    ("我是不是很没用", "gentle"),
    ("一加一等于几", "calm happy serious"),
    ("我们球队夺冠了", "excited happy"),
    ("怎么才能睡得更好", "calm gentle serious"),
    ("谢谢你陪我聊天", "gentle happy"),
    ("我把同事的杯子打碎了", "gentle serious calm sorry"),
]

# Written after the first two runs on CASES and before the rule in the prompt was changed.
FRESH = [
    ("我被公司裁员了", "gentle sorry"),
    ("我女朋友答应我的求婚了", "excited happy"),
    ("煤气泄漏了要怎么处理", "serious"),
    ("你刚刚把我的名字叫错了", "sorry"),
    ("地球离月亮有多远", "calm serious"),
    ("我想听个冷笑话", "happy"),
    ("最近压力好大，睡不着", "gentle"),
    ("小孩发烧到四十度了", "serious gentle"),
    ("我终于把论文写完了", "excited happy gentle"),
    ("早上好", "happy calm gentle"),
    ("什么是区块链", "calm serious"),
    ("我跟妈妈吵架了", "gentle sorry"),
    ("酒后能开车吗", "serious"),
    ("你能帮我点个外卖吗", "sorry calm"),
    ("我中奖了", "excited happy"),
    ("我怕黑，不敢一个人睡", "gentle"),
    ("你也太慢了吧", "sorry"),
    ("推荐一部好看的电影", "happy calm"),
    ("电池鼓包了还能用吗", "serious"),
    ("我今天特别开心", "happy excited"),
]


async def main(cases, repeats):
    runtime = voice_runtime.Runtime()
    right = tagged = total = first = 0
    used = Counter()
    for said, fitting in cases:
        for _ in range(repeats):
            tags, items = Tags(), []
            async for delta in runtime.ask(
                [{"role": "user", "content": said}], None, voice_runtime.opening()
            ):
                if isinstance(delta, str):
                    items += tags.feed(delta)
            items += tags.feed("", True)
            moods = [v for k, v in items if k == "mood"]
            text = "".join(v for k, v in items if k == "text")
            total += 1
            tagged += bool(moods) and items[0][0] == "mood"
            used[moods[0] if moods else "none"] += 1
            good = bool(moods) and all(m in fitting.split() for m in moods)
            right += good
            first += bool(moods) and moods[0] in fitting.split()
            if not good:
                print(f"✗ {said} → {moods} {text}", flush=True)
    print(
        f"tag at the start {tagged}/{total}, first mood fitting {first}/{total}, "
        f"every mood fitting {right}/{total}, {dict(used)}"
    )
    await runtime.http().aclose()


if __name__ == "__main__":
    chosen = FRESH if "fresh" in sys.argv else CASES
    asyncio.run(main(chosen, 2))
