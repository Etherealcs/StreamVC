"""Speculative generation started on a stable partial transcript.

The speculation runs no tools, writes no history and has no TTS or visible output, so it
can always be thrown away. A tool call in it is only recorded; whoever adopts it decides. If the final transcript matches, the real turn *adopts* the
running generation: tokens already produced are replayed instantly and the rest keep
streaming live. Nothing is thrown away just because the answer is not finished yet.
"""

import asyncio


class Speculation:
    def __init__(self, key, source):
        self.key = key
        self._tokens = []
        self._finished = False
        self._error = None
        self._wake = asyncio.Event()
        self.task = asyncio.create_task(self._run(source))

    @property
    def buffered(self):
        """Tokens already generated; how much head start adopting this gives."""
        return len(self._tokens)

    @property
    def done(self):
        return self._finished

    async def _run(self, source):
        try:
            async for token in source:
                self._tokens.append(token)
                self._wake.set()
        except asyncio.CancelledError:
            self._error = asyncio.CancelledError("speculation cancelled")
            raise
        except Exception as exc:
            self._error = exc
        finally:
            self._finished = True
            self._wake.set()

    def cancel(self):
        self.task.cancel()

    async def stream(self):
        """Replay buffered tokens, then follow the live generation until it ends."""
        index = 0
        while True:
            while index < len(self._tokens):
                yield self._tokens[index]
                index += 1
            if self._finished:
                if self._error is not None:
                    raise RuntimeError("speculation failed") from self._error
                return
            self._wake.clear()
            await self._wake.wait()
