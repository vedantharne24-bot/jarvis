"""Runs Jarvis and brings it back if it ever stops. This is what starts at login.

Laptops can go weeks between logins, so without this a single failure would leave
Jarvis silent until the next one.
"""
import logging
import logging.handlers
import os
import subprocess
import sys
import time

from . import config, instance

STABLE_SECONDS = 60.0
FIRST_DELAY_SECONDS = 5
MAX_DELAY_SECONDS = 60


def next_delay(previous, ran_for):
    """Come back quickly from a one-off failure, more slowly if it keeps failing at once."""
    if ran_for >= STABLE_SECONDS:
        return FIRST_DELAY_SECONDS
    return min(previous * 2, MAX_DELAY_SECONDS)


def main():
    config.LOGS.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.handlers.RotatingFileHandler(
                config.LOGS / "watchdog.log", maxBytes=200_000, backupCount=1, encoding="utf-8"
            )
        ],
    )
    log = logging.getLogger("watchdog")
    if not instance.claim("JarvisWatchdog"):
        log.info("Watchdog is already running")
        return
    (config.LOGS / "watchdog.pid").write_text(str(os.getpid()))
    log.info("Watchdog started")

    delay = FIRST_DELAY_SECONDS
    while True:
        started = time.monotonic()
        code = subprocess.run([sys.executable, "-m", "jarvis"], cwd=config.ROOT).returncode
        ran_for = time.monotonic() - started
        delay = next_delay(delay, ran_for)
        log.warning("Jarvis stopped after %.0f seconds with exit code %#x. Restarting in %d seconds.",
                    ran_for, code & 0xFFFFFFFF, delay)
        time.sleep(delay)


if __name__ == "__main__":
    main()
