"""Rules vs meaning-based classification of interjections (voice_semantic_data.TESTS).

Variants
  rules      voice_intent.intent (keywords and length), what the assistant used before
  retrieval  nearest labelled example by FAISS over bge-m3 embeddings
  judge      the language model alone, reply constrained to the three labels
  hybrid     retrieval when sure, otherwise the language model (what the assistant uses)
Starts the local Ollama like the assistant does; stop the assistant first.
Even-numbered tests are the tuning half for the thresholds, odd-numbered the held-out half.
"""

import asyncio
import statistics
import sys
import time

from voice_config import settings
from voice_intent import intent
from voice_runtime import runtime
from voice_semantic import Semantic
from voice_semantic_data import ACCEPT, COMPOUND, TESTS

CUT = {"stop", "interrupt"}
CONTEXT = "采样率是指每秒钟对声音采样的次数，常见的有十六千赫兹"


def score(rows):
    """rows: (expected, predicted, tag). 'uncertain' is treated as keep playing."""
    n = len(rows)
    right = sum(e == p for e, p, _ in rows)
    back = [r for r in rows if r[0] == "backchannel"]
    cut = [r for r in rows if r[0] in CUT]
    false_cut = sum(p in CUT for _, p, _ in back)
    missed = sum(p not in CUT for _, p, _ in cut)
    by_tag = {}
    for tag in ("easy", "hard", "noisy"):
        sub = [r for r in rows if r[2] == tag]
        by_tag[tag] = f"{sum(e == p for e, p, _ in sub)}/{len(sub)}"
    return (
        f"{right / n:5.1%} ({right}/{n})  false-cut {false_cut}/{len(back)}  "
        f"missed-cut {missed}/{len(cut)}  easy {by_tag['easy']} hard {by_tag['hard']} noisy {by_tag['noisy']}"
    )


async def predict(name, fn, items):
    rows, times = [], []
    for text, label, tag in items:
        t = time.perf_counter()
        predicted = await fn(text)
        times.append((time.perf_counter() - t) * 1000)
        rows.append((label, predicted, tag))
    return rows, times


async def main():
    runtime.speech = (
        object()
    )  # skip loading the speech models: only the language side is needed
    await runtime.prepare()
    await runtime.warm()
    await runtime.embed(["预热"])
    await runtime.judge_intent("好的", CONTEXT)

    async def rules(text):
        return intent(text)

    def make(sure, judge, split):
        sem = Semantic(
            runtime.embed,
            runtime.judge_intent if judge else None,
            sure=sure,
            discard=max(sure, settings.semantic_sure_discard),
            novel=settings.semantic_novel if sure <= 1 else 0.0,  # sure > 1: judge only
            margin=settings.semantic_margin,
            timeout=30,
            split=split,
        )

        async def fn(text):
            return (await sem.classify(text, CONTEXT)).label

        return fn, sem

    tune = [t for i, t in enumerate(TESTS) if i % 2 == 0]
    held = [t for i, t in enumerate(TESTS) if i % 2 == 1]
    compound = [(text, label, "hard") for text, label in COMPOUND]
    print(
        f"{len(TESTS)} test utterances ({len(tune)} tuning, {len(held)} held out) and {len(compound)} compound ones written afterwards\n"
    )

    print(
        "== threshold sweep, hybrid with clause splitting, tuning half (retrieval trusted when similarity >= sure and gap >= margin)"
    )
    for sure in (0.6, 0.7, 0.8, 0.9, 2.0):
        fn, sem = make(sure, True, True)
        rows, _ = await predict("hybrid", fn, tune)
        judged = sum(v.source == "judge" for v in sem.cache.values())
        print(f"sure={sure:3.1f}  {score(rows)}   judge used {judged}/{len(tune)}")

    sure = settings.semantic_sure
    variants = (
        ("rules", rules),
        ("retrieval, whole", make(sure, False, False)[0]),
        ("retrieval, clauses", make(sure, False, True)[0]),
        ("judge only", make(2.0, True, False)[0]),
        ("hybrid, whole", make(sure, True, False)[0]),
        ("hybrid, clauses", make(sure, True, True)[0]),
    )
    for title, items in (
        (f"held-out half, sure={sure}", held),
        ("all single-intent tests", TESTS),
        ("compound utterances (written after the first run)", compound),
        ("acceptance set (never tuned on)", [(t, x, "hard") for t, x in ACCEPT]),
    ):
        print(f"\n== {title}")
        for name, fn in variants:
            rows, times = await predict(name, fn, items)
            p95 = sorted(times)[max(0, int(len(times) * 0.95) - 1)]
            print(
                f"{name:19s} {score(rows)}   p50 {statistics.median(times):4.0f} ms p95 {p95:4.0f} ms"
            )
            if title.startswith("compound") and name in (
                "rules",
                "retrieval, whole",
                "hybrid, clauses",
            ):
                wrong = [
                    (t, e, p)
                    for (t, _, _), (e, p, _) in zip(items, rows, strict=True)
                    if e != p
                ]
                print(
                    "                    wrong:",
                    "; ".join(f"{t}[{e}->{p}]" for t, e, p in wrong) or "none",
                )
    await runtime.shutdown()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
