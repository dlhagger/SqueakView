"""Defer Python signal handling until normal lifecycle code can take locks."""
from __future__ import annotations

import threading


class StopSignal:
    """Signal callback that records intent without locks, logging, or teardown.

    Event.set() can deadlock when a Python signal interrupts Event.wait() while
    its non-reentrant condition lock is held. Poll the signal alongside the
    normal event; only ordinary lifecycle code may set that event or log.
    """

    def __init__(self) -> None:
        self.signum: int | None = None

    def __call__(self, signum: int, _frame) -> None:
        self.signum = signum

    @property
    def requested(self) -> bool:
        return self.signum is not None

    def wait(self, event: threading.Event, timeout: float) -> bool:
        """Wait at most timeout seconds, then observe deferred stop intent."""
        return self.requested or event.wait(timeout) or self.requested
