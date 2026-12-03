"""Notices when you come back to the laptop: unlocking, or resuming from sleep."""
import ctypes
import threading
import time

from . import config

DESKTOP_SWITCHDESKTOP = 0x0100


def is_locked():
    """The input desktop can't be opened while the lock screen is showing."""
    user32 = ctypes.windll.user32
    user32.OpenInputDesktop.restype = ctypes.c_void_p
    desktop = user32.OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)
    if not desktop:
        return True
    user32.CloseDesktop.argtypes = [ctypes.c_void_p]
    user32.CloseDesktop(desktop)
    return False


class ReturnDetector:
    """Feed it the time and lock state. It returns True when a greeting is due."""

    def __init__(self):
        self._last_seen = None
        self._locked_since = None
        self._resumed_while_locked = False
        self._last_greeting = None

    def update(self, now, locked):
        slept = self._last_seen is not None and now - self._last_seen >= config.RESUME_GAP_SECONDS
        self._last_seen = now

        if locked:
            if self._locked_since is None:
                self._locked_since = now
            self._resumed_while_locked = self._resumed_while_locked or slept
            return False

        away_long_enough = slept
        if self._locked_since is not None:
            away_long_enough = (
                slept
                or self._resumed_while_locked
                or now - self._locked_since >= config.MIN_LOCK_SECONDS
            )
            self._locked_since = None
            self._resumed_while_locked = False

        if not away_long_enough:
            return False
        if (
            self._last_greeting is not None
            and now - self._last_greeting < config.GREETING_COOLDOWN_SECONDS
        ):
            return False
        self._last_greeting = now
        return True


def watch(on_return, interval=2.0):
    """Call on_return from a background thread each time you come back."""

    def loop():
        detector = ReturnDetector()
        while True:
            # Wall clock on purpose: unlike monotonic time, it always counts sleep.
            if detector.update(time.time(), is_locked()):
                on_return()
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True).start()
