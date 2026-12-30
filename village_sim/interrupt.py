"""Ctrl+C for programs that run a village tick by tick."""

from __future__ import annotations

import signal


class StopAfterTick:
    """Turn the first Ctrl+C into a request to stop, which the loop checks between ticks.

    An exception in the middle of a tick would lose the tick, and with it all
    since the last save. A second Ctrl+C interrupts at once, as usual. A process
    that ignores Ctrl+C, such as a background job of a script, still does.

        with StopAfterTick() as stop:
            while not stop.requested:
                engine.step()
    """

    def __enter__(self) -> StopAfterTick:
        self.requested = False
        self._previous = signal.getsignal(signal.SIGINT)
        if self._previous is not signal.SIG_IGN:
            signal.signal(signal.SIGINT, self._request)
        return self

    def __exit__(self, *exc_info: object) -> None:
        signal.signal(signal.SIGINT, self._previous)

    def _request(self, signum: int, frame: object) -> None:
        self.requested = True
        signal.signal(signal.SIGINT, self._previous)
