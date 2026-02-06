"""rate_limit.py

Small process-local request rate limiter for API clients.
"""

from __future__ import annotations

from collections import deque
import threading
import time


class RequestRateLimiter:
    """Simple rolling-window limiter based on requests-per-minute."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, int(rpm))
        self._lock = threading.Lock()
        self._window = deque()  # request timestamps (seconds)

    def wait_for_slot(self) -> None:
        while True:
            wait_s = 0.0
            now = time.time()
            with self._lock:
                cutoff = now - 60.0
                while self._window and self._window[0] < cutoff:
                    self._window.popleft()
                if len(self._window) < self.rpm:
                    self._window.append(now)
                    return
                wait_s = max(0.05, 60.0 - (now - self._window[0]))
            time.sleep(wait_s)
