"""What Jarvis says when you arrive, and what it brings up without being asked."""
import datetime
import logging
import random
import sqlite3
import time

import psutil

from . import config, memory, session

log = logging.getLogger(__name__)

WELCOMES = (
    "Welcome back, {title}.",
    "Good to have you back, {title}.",
    "Welcome back, {title}. Everything is as you left it.",
    "Back so soon, {title}? Ready when you are.",
)
BATTERY_CHECK_SECONDS = 30.0


def part_of_day(now):
    if 5 <= now.hour < 12:
        return "Good morning"
    if 12 <= now.hour < 17:
        return "Good afternoon"
    if 17 <= now.hour < 23:
        return "Good evening"
    return "Burning the midnight oil, I see"


def clock_text(moment):
    return f"{moment.hour % 12 or 12}:{moment:%M %p}"


def ordinal(day):
    suffix = "th" if 11 <= day % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def battery_note():
    battery = psutil.sensors_battery()
    if battery is None or battery.power_plugged or battery.percent > 30:
        return ""
    return f"Battery is at {battery.percent:.0f} percent, so a charger would be wise."


def reminders_note(now):
    """Today's reminders, said as part of the briefing."""
    end_of_day = datetime.datetime.combine(now.date(), datetime.time.max).timestamp()
    today = [row for row in memory.store().pending_reminders() if row[2] <= end_of_day]
    if not today:
        return ""
    _, message, due = today[0]
    first = f"{clock_text(datetime.datetime.fromtimestamp(due))}: {message or 'a timer'}"
    if len(today) == 1:
        return f"You have one reminder today, at {first}."
    return f"You have {len(today)} reminders today. The first is at {first}."


def weather_note():
    from . import weather

    try:
        city = memory.store().setting("city")
        return weather.summary(city, timeout=3) if city else ""
    except Exception as error:  # A greeting should never fail because the internet did.
        log.info("No weather for the briefing: %r", error)
        return ""


def _first_today(now):
    """True once per day, for the first greeting."""
    today = now.date().isoformat()
    store = memory.store()
    if store.setting("last_briefing") == today:
        return False
    store.set_setting("last_briefing", today)
    return True


def briefing(now, returning):
    opening = f"{part_of_day(now)}, {config.TITLE}."
    if not returning:
        opening += " Jarvis online, all systems ready."
    parts = [
        opening,
        f"It's {clock_text(now)} on {now:%A} the {ordinal(now.day)}.",
        battery_note(),
        reminders_note(now),
        weather_note(),
    ]
    return " ".join(part for part in parts if part)


def compose(returning=False, away_seconds=None, now=None):
    """The greeting for this arrival. Empty when you only stepped away for a moment."""
    now = now or datetime.datetime.now()
    if returning and away_seconds is not None and away_seconds < config.QUIET_RETURN_SECONDS:
        return ""
    try:
        first_today = _first_today(now)
        if not returning or first_today or (away_seconds or 0) >= config.BRIEFING_AWAY_SECONDS:
            return briefing(now, returning)
    except sqlite3.Error:
        log.exception("Could not read memory for the greeting")
    welcome = random.choice(WELCOMES).format(title=config.TITLE)
    return f"{welcome} {battery_note()}".strip()


class BatteryWatch:
    """Speaks up once each time the battery drops past a warning level while unplugged."""

    def __init__(self):
        self._warned = set()
        self._next_check = 0.0

    def messages(self):
        if time.monotonic() < self._next_check:
            return []
        self._next_check = time.monotonic() + BATTERY_CHECK_SECONDS
        battery = psutil.sensors_battery()
        if battery is None or battery.power_plugged:
            self._warned.clear()
            return []
        passed = {level for level in config.BATTERY_WARNINGS if battery.percent <= level}
        if not passed - self._warned or session.is_locked():
            return []
        self._warned |= passed
        return [self.warning(battery.percent)]

    @staticmethod
    def warning(percent):
        title = config.TITLE
        if percent <= 5:
            return f"Battery critical at {percent:.0f} percent, {title}. Plug in now, or we both go dark."
        if percent <= 10:
            return f"Battery at {percent:.0f} percent, {title}. I'd strongly suggest a charger."
        return f"Battery at {percent:.0f} percent, {title}. You may want to plug in."
