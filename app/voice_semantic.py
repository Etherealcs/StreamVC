"""Meaning-based classification of what the user says over the assistant.

Stage 1 embeds the utterance and searches a FAISS index of labelled example phrases
(`voice_semantic_data.EXEMPLARS`). A close, unambiguous match decides. Agreement and a bare
stop discard what the user said, so they need a closer match than a request; speech that
resembles neither is new content and counts as a request. Stage 2 asks the local language
model about the rest, with the answer being spoken as context and the reply constrained to
the three labels. Callers fall back to the rule classifier in `voice_intent` when neither
stage can answer in time.
"""

import asyncio
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from voice_semantic_data import EXEMPLARS, LABELS

log = logging.getLogger("uvicorn.error")
CACHE = 256
CLAUSE = re.compile(r"[，,。.！!？?；;、…\s]+")
PRIORITY = {"interrupt": 2, "stop": 1, "backchannel": 0}
MAX_CLAUSES = 4
MIN_NOVEL = 4  # characters; shorter speech is often a misheard "yes", not new content


@dataclass(frozen=True)
class Verdict:
    label: str
    source: str  # "retrieval", "novel" or "judge"
    similarity: float


def clauses(text):
    """Non-empty clauses, at most the last few: a request usually comes last."""
    parts = [part for part in CLAUSE.split(text) if part]
    return parts[-MAX_CLAUSES:] or [text.strip()]


def unit(vectors):
    vectors = np.ascontiguousarray(vectors, dtype="float32")
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


class Semantic:
    """``embed(texts) -> array`` and ``judge(text, context) -> label`` are async."""

    def __init__(
        self,
        embed,
        judge=None,
        *,
        sure=0.7,
        discard=0.85,
        novel=0.7,
        margin=0.03,
        timeout=3.0,
        split=False,
    ):
        self.embed, self.judge, self.split = embed, judge, split
        self.sure, self.discard, self.novel = sure, discard, novel
        self.margin, self.timeout = margin, timeout
        self.index = None
        self.labels = []
        self.cache = OrderedDict()
        self.lock = asyncio.Lock()

    async def build(self):
        """Embed the example phrases once and index them."""
        import faiss

        async with self.lock:
            if self.index is not None:
                return
            texts, labels = [], []
            for label, phrases in EXEMPLARS.items():
                texts += phrases
                labels += [label] * len(phrases)
            vectors = unit(await self.embed(texts))
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.labels, self.index = labels, index

    async def retrieve(self, texts):
        """Per text: the similarity of the nearest example of each label."""
        await self.build()
        sims, ids = self.index.search(unit(await self.embed(texts)), self.index.ntotal)
        out = []
        for row_sims, row_ids in zip(sims, ids, strict=True):
            best = dict.fromkeys(LABELS, 0.0)
            for sim, i in zip(row_sims, row_ids, strict=True):
                best[self.labels[i]] = max(best[self.labels[i]], float(sim))
            out.append(best)
        return out

    def decide(self, text, best):
        """(label, source, similarity); source is None when the examples do not settle it."""
        label, runner = sorted(best, key=best.get, reverse=True)[:2]
        sim = best[label]
        need = self.sure if label == "interrupt" else self.discard
        if sim >= need and sim - best[runner] >= self.margin:
            return label, "retrieval", sim
        long_enough = len(CLAUSE.sub("", text)) >= MIN_NOVEL
        if long_enough and max(best["backchannel"], best["stop"]) < self.novel:
            return "interrupt", "novel", sim
        return label, None, sim

    async def classify(self, text, context=""):
        key = (text.strip().lower(), context[-40:])
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        verdict = await asyncio.wait_for(self._classify(text, context), self.timeout)
        self.cache[key] = verdict
        if len(self.cache) > CACHE:
            self.cache.popitem(last=False)
        return verdict

    async def _classify(self, text, context):
        parts = clauses(text) if self.split else [text.strip()]
        found = await self.retrieve(parts)
        votes = [self.decide(p, best) for p, best in zip(parts, found, strict=True)]
        # A request wins over agreement or a stop word in the same utterance.
        label, source, _ = max(votes, key=lambda vote: PRIORITY[vote[0]])
        sim = min(vote[2] for vote in votes)
        if self.judge is not None and any(vote[1] is None for vote in votes):
            answer = await self.judge(text, context)
            if answer in LABELS:
                return Verdict(answer, "judge", sim)
        return Verdict(label, source or "retrieval", sim)
