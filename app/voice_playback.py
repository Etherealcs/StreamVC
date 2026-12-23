"""Playback bookkeeping: what the audio device actually finished playing."""

import asyncio
import time
from collections import deque


class History:
    """The conversation as sent to the model: whole turns, newest kept.

    A turn is the user's message, any tool calls with their results, and what was heard of
    the answer. Dropping whole turns never separates a tool result from its call.
    """

    def __init__(self, turns, chars):
        self.turns, self.chars = deque(maxlen=turns), chars

    def __iter__(self):
        return (m for turn in self.turns for m in turn)

    def __getitem__(self, index):
        return list(self)[index]

    def __len__(self):
        return sum(map(len, self.turns))

    def clear(self):
        self.turns.clear()

    def extend(self, turn):
        self.turns.append(list(turn))
        while len(self.turns) > 1 and self.size() > self.chars:
            self.turns.popleft()

    def size(self):
        calls = (str(m.get("tool_calls", "")) for m in self)
        return sum(len(m.get("content") or "") for m in self) + sum(map(len, calls))

    def last_said(self):
        """The assistant's latest words that were heard."""
        said = (m["content"] for m in reversed(self) if m["role"] == "assistant")
        return next((text for text in said if text), "")


class Playback:
    """Only a contiguous prefix acknowledged by the audio device is eligible for memory.

    The same acknowledgements double as flow control: the pipeline does not
    synthesize further than ``window`` segments ahead of what the client has played,
    so an interrupted answer wastes at most a few segments of compute.
    """

    def __init__(self, user):
        self.user = user
        self.parts = []
        self.count = 0
        self.done = False
        self.gated = True
        self.fillers = set()  # indices of parts that only bridged a wait
        self.trace = []  # tool messages of this turn
        self.acted = False  # something was changed, which must be remembered
        self.ends_at = 0.0  # when everything sent so far will have been played
        self._progress = asyncio.Event()

    @property
    def in_flight(self):
        """Text segments with audio the device has not finished.

        A segment may reach the client as several audio pieces (only the first carries
        the text, the others are empty strings), so this counts segments, not pieces.
        """
        starts = [i for i, text in enumerate(self.parts) if text]
        if not starts:
            return len(self.parts) - self.count
        ends = [*starts[1:], len(self.parts)]
        return sum(self.count < end for end in ends)

    def sent(self, text, seconds, filler=False):
        """Record one audio piece on its way to the listener."""
        if filler:
            self.fillers.add(len(self.parts))
        self.parts.append(text)
        self.ends_at = max(self.ends_at, time.monotonic()) + seconds

    def ack(self, index):
        """Accept only the next expected index. Duplicates, gaps and bools are ignored."""
        if type(index) is int and index == self.count and index < len(self.parts):
            self.count += 1
            self._progress.set()
            return True
        return False

    async def wait_capacity(self, window, timeout):
        """Wait until fewer than ``window`` segments are unplayed.

        Returns False once if the client stops acknowledging; gating is then disabled
        for the rest of the turn so a client without ACK support still gets its audio.
        """
        while self.gated and self.in_flight >= window:
            self._progress.clear()
            try:
                await asyncio.wait_for(self._progress.wait(), timeout)
            except asyncio.TimeoutError:
                self.gated = False
                return False
        return True

    def heard(self):
        """The played part of the answer, without fillers."""
        played = enumerate(self.parts[: self.count])
        return "".join(text for i, text in played if i not in self.fillers)

    def commit(self, history):
        """Remember this turn as far as it was heard. A change that was made is remembered
        even when its confirmation was not: the calendar has it either way."""
        heard = self.heard()
        if not heard and not self.acted:
            return
        answer = [{"role": "assistant", "content": heard}] if heard else []
        history.extend([self.user, *self.trace, *answer])
