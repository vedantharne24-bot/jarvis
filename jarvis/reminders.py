"""Works out when a reminder is due, and announces it when you are there to hear it."""
import datetime
import logging
import sqlite3

from . import config, memory, session
from .errors import ToolError

log = logging.getLogger(__name__)

CLOCK_FORMATS = ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
LATE_SECONDS = 120


def _parse_clock(text):
    cleaned = text.strip().upper().replace(".", "")
    for clock_format in CLOCK_FORMATS:
        try:
            return datetime.datetime.strptime(cleaned, clock_format).time()
        except ValueError:
            pass
    raise ToolError(f"I did not understand the time {text}.")


def _parse_day(now, text):
    cleaned = text.strip().lower()
    today = now.date()
    if cleaned == "today":
        return today
    if cleaned == "tomorrow":
        return today + datetime.timedelta(days=1)
    if cleaned == "day after tomorrow":
        return today + datetime.timedelta(days=2)
    cleaned = cleaned.removeprefix("next ").removeprefix("this ")
    if cleaned in WEEKDAYS:
        ahead = (WEEKDAYS.index(cleaned) - today.weekday()) % 7 or 7
        return today + datetime.timedelta(days=ahead)
    try:
        return datetime.date.fromisoformat(cleaned)
    except ValueError:
        raise ToolError(f"I did not understand the day {text}.") from None


def parse_due(now, in_minutes=None, at=None, day=None):
    """Turn what the AI model asked for into a date and time in the future."""
    if in_minutes not in (None, "", 0):
        try:
            minutes = float(in_minutes)
        except (TypeError, ValueError):
            raise ToolError(f"I did not understand {in_minutes} minutes.") from None
        if minutes <= 0:
            raise ToolError("That time has already passed.")
        return now + datetime.timedelta(minutes=minutes)
    if not at:
        raise ToolError("I need to know when to remind you.")
    try:
        full = datetime.datetime.fromisoformat(str(at))
        if full.tzinfo is None and ("T" in str(at) or " " in str(at)):
            if full <= now:
                raise ToolError("That time has already passed.")
            return full
    except ValueError:
        pass
    clock = _parse_clock(str(at))
    if day:
        due = datetime.datetime.combine(_parse_day(now, str(day)), clock)
        if due <= now:
            raise ToolError("That time has already passed.")
        return due
    due = datetime.datetime.combine(now.date(), clock)
    return due if due > now else due + datetime.timedelta(days=1)


def clock_text(moment):
    return f"{moment.hour % 12 or 12}:{moment:%M %p}"


def describe_due(due, now):
    difference = (due.date() - now.date()).days
    if difference == 0:
        when = "today"
    elif difference == 1:
        when = "tomorrow"
    else:
        when = f"on {due:%A} {due.day} {due:%B}"
    return f"{clock_text(due)} {when}"


def announcement(message, due, now):
    if (now - due).total_seconds() > LATE_SECONDS:
        lead = f"You asked me to remind you at {clock_text(due)}, {config.TITLE}"
        return f"{lead}: {message}." if message else f"{lead}. That time has passed."
    if message:
        return f"Excuse me, {config.TITLE}. Reminder: {message}."
    return f"Time's up, {config.TITLE}."


def due_messages():
    """What to say now. Waits while the screen is locked, so nothing is said to an empty room."""
    try:
        if session.is_locked():
            return []
        now = datetime.datetime.now()
        store = memory.store()
        messages = []
        for reminder_id, message, due in store.due_reminders(now.timestamp()):
            store.finish_reminder(reminder_id)
            messages.append(announcement(message, datetime.datetime.fromtimestamp(due), now))
        return messages
    except sqlite3.Error:
        log.exception("Could not read reminders")
        return []
