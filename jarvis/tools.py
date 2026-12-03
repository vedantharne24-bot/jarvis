"""What Jarvis can do on the laptop.

A tool with a `confirm` function never runs until you say yes out loud. brain.py
enforces that in code, so the AI model cannot skip the question.
"""
import ctypes
import datetime
import difflib
import json
import os
import re
import subprocess
import urllib.parse
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import psutil

from . import config, files, memory, reminders
from .errors import ToolError


def _integer(params, name):
    return {"type": "object", "properties": {name: {"type": "integer", **params}}, "required": [name]}


def _string(name, description):
    return {
        "type": "object",
        "properties": {name: {"type": "string", "description": description}},
        "required": [name],
    }


# Status

def get_status():
    now = datetime.datetime.now()
    parts = [now.strftime("It is %I:%M %p on %A, %d %B %Y.")]
    battery = psutil.sensors_battery()
    if battery:
        state = "charging" if battery.power_plugged else "on battery"
        parts.append(f"Battery {battery.percent:.0f} percent, {state}.")
    parts.append(f"CPU {psutil.cpu_percent(interval=0.2):.0f} percent.")
    parts.append(f"Memory {psutil.virtual_memory().percent:.0f} percent used.")
    return " ".join(parts)


# Apps

APP_ALIASES = {
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "browser": "microsoft edge",
    "edge": "microsoft edge",
    "chrome": "google chrome",
    "word": "microsoft word",
    "excel": "microsoft excel",
    "powerpoint": "microsoft powerpoint",
    "explorer": "file explorer",
    "files": "file explorer",
    "terminal": "windows terminal",
}
PROCESS_ALIASES = {
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "google chrome": "chrome",
    "word": "winword",
    "microsoft word": "winword",
    "microsoft excel": "excel",
    "powerpoint": "powerpnt",
    "microsoft powerpoint": "powerpnt",
    "calculator": "calculatorapp",
    "terminal": "windowsterminal",
    "windows terminal": "windowsterminal",
}
PROTECTED_PROCESSES = {
    "system", "registry", "smss", "csrss", "wininit", "winlogon", "services", "lsass",
    "svchost", "dwm", "explorer", "fontdrvhost", "python", "pythonw", "ollama",
}
_start_apps = {}


def match_app(name, apps):
    """Find the best app name. Prefers whole words so "word" won't open "WordPad"."""
    wanted = name.lower().strip()
    wanted = APP_ALIASES.get(wanted, wanted)
    lowered = {app.lower(): app for app in apps if "uninstall" not in app.lower()}
    if wanted in lowered:
        return lowered[wanted]
    pattern = re.compile(rf"\b{re.escape(wanted)}\b")
    whole_word = sorted((a for a in lowered if pattern.search(a)), key=len)
    if whole_word:
        return lowered[whole_word[0]]
    close = difflib.get_close_matches(wanted, list(lowered), n=1, cutoff=0.88)
    return lowered[close[0]] if close else None


def _load_start_apps():
    output = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-StartApps | ConvertTo-Json -Compress"],
        capture_output=True, text=True, encoding="utf-8", timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW, check=True,
    ).stdout
    items = json.loads(output)
    return {item["Name"]: item["AppID"] for item in items}


def open_app(name):
    global _start_apps
    match = match_app(name, _start_apps)
    if match is None:
        _start_apps = _load_start_apps()
        match = match_app(name, _start_apps)
    if match is None:
        raise ToolError(f"I could not find an app called {name} on this laptop.")
    subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{_start_apps[match]}"])
    return f"Opened {match}."


def _running_process(name):
    wanted = name.lower().strip()
    wanted = PROCESS_ALIASES.get(wanted, wanted).replace(" ", "")
    if wanted in PROTECTED_PROCESSES:
        raise ToolError(f"{name} is part of the system, so I will not close it.")
    for process in psutil.process_iter(["name"]):
        exe = (process.info["name"] or "").lower()
        if exe.removesuffix(".exe") == wanted:
            return exe
    raise ToolError(f"{name} does not appear to be running.")


def describe_close_app(name):
    _running_process(name)
    return f"Close {name}? Any unsaved work could be lost."


def close_app(name):
    exe = _running_process(name)
    # No /F: the app gets the chance to ask about saving.
    result = subprocess.run(
        ["taskkill", "/IM", exe], capture_output=True, text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode != 0:
        raise ToolError(f"{name} refused to close.")
    return f"Asked {name} to close."


# Web and folders

def open_website(url):
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url
    webbrowser.open(url)
    return f"Opened {url}."


def open_web_search(query):
    webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(query))
    return f"Opened a browser search for {query}."


def search_web(query):
    from . import web

    return web.search(query)


def read_screen():
    from . import screen

    return screen.read_screen()


# Folders and files

# Opening these would run them, so Jarvis only shows them in their folder.
RUNNABLE_TYPES = {
    ".exe", ".com", ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh",
    ".msi", ".msp", ".scr", ".pif", ".hta", ".cpl", ".jar", ".lnk", ".url", ".reg", ".inf", ".py", ".pyw",
}


def _open_path(path):
    path = Path(path)
    if path.is_dir():
        os.startfile(path)
        return f"Opened the folder {path}."
    if path.suffix.lower() in RUNNABLE_TYPES:
        subprocess.Popen(["explorer.exe", f"/select,{path}"])
        return f"Showed {path} in its folder. I do not run programs or scripts this way."
    os.startfile(path)
    return f"Opened {path}."


def _find_and_open(name, kind, location):
    label = "folder" if kind == "folder" else "file"
    if Path(name).is_absolute() and Path(name).exists():
        return _open_path(name)
    result = _search_with_fallback(name, kind, location)
    if not result.matches:
        if result.complete:
            raise ToolError(f"I searched and found no {label} called {name}.")
        raise ToolError(
            f"I searched for {config.FILE_SEARCH_SECONDS:.0f} seconds and found no {label} called {name}. "
            "It may be deeper down, so tell me which drive or folder it is in."
        )
    best = result.matches[0]
    if best.score < files.OPEN_SCORE:
        return f"I found no {label} called exactly {name}, so I opened nothing. The closest is {best.path}."
    message = _open_path(best.path)
    inside = best.path + os.sep
    others = [m for m in result.matches[1:] if m.score >= files.OPEN_SCORE and not m.path.startswith(inside)]
    if len(others) == 1:
        message += f" There is one other match: {others[0].path}."
    elif others:
        message += f" There are {len(others)} other matches, such as {others[0].path}."
    return message


def _search_with_fallback(name, kind, location):
    """The AI model sometimes invents a location, so a failed search there isn't the end."""
    try:
        roots = files.resolve_location(location)
    except ToolError:
        roots = None
    if roots is None:
        return files.search(name, kind=kind)
    nearby = files.search(name, kind=kind, roots=roots, budget=config.FILE_SEARCH_SECONDS / 2)
    if nearby.matches and nearby.matches[0].score >= files.OPEN_SCORE:
        return nearby
    everywhere = files.search(name, kind=kind)
    if not nearby.matches or (everywhere.matches and everywhere.matches[0].score > nearby.matches[0].score):
        return everywhere
    return nearby


def open_folder(name, location=None):
    wanted = files.clean_place(name)
    if wanted in ("this pc", "my computer", "computer"):
        subprocess.Popen(["explorer.exe", "shell:MyComputerFolder"])
        return "Opened This PC."
    root = files.drive_root(wanted)
    if root:
        return _open_path(root)
    known = files.known_folders().get(wanted)
    if known is not None and known.exists() and files.drive_root(location) is None:
        return _open_path(known)
    return _find_and_open(name, "folder", location)


def open_file(name, location=None):
    return _find_and_open(name, "file", location)


# Memory

def remember(fact):
    if not memory.store().add_fact(fact):
        return "I already knew that."
    return f"Remembered: {fact}"


def _facts_to_forget(fact):
    matches = memory.store().find_facts(fact)
    if not matches:
        raise ToolError(f"I have nothing saved about {fact}.")
    return matches


def describe_forget(fact):
    return "Forget this: " + "; ".join(text.rstrip(".") for _, text in _facts_to_forget(fact)) + "?"


def forget(fact):
    matches = _facts_to_forget(fact)
    memory.store().delete_facts([fact_id for fact_id, _ in matches])
    return "Forgotten: " + "; ".join(text for _, text in matches)


def recall_conversations(keywords=None, days_ago=None):
    rows = memory.store().search_turns(keywords or "", days_ago)
    if not rows:
        return "I found nothing about that in past conversations."
    lines = []
    for _, text, at, role in rows:
        moment = datetime.datetime.fromtimestamp(at)
        speaker = "User" if role == "user" else "Jarvis"
        lines.append(f"{moment:%d %B} {reminders.clock_text(moment)}, {speaker}: {text}")
    return "From past conversations:\n" + "\n".join(lines)


# Reminders and timers

def set_reminder(message="", in_minutes=None, at=None, day=None):
    now = datetime.datetime.now()
    due = reminders.parse_due(now, in_minutes, at, day)
    memory.store().add_reminder(message.strip(), due.timestamp())
    what = f": {message.strip()}" if message.strip() else ""
    return f"Set for {reminders.describe_due(due, now)}{what}."


def list_reminders():
    pending = memory.store().pending_reminders()
    if not pending:
        return "There are no reminders set."
    now = datetime.datetime.now()
    lines = [
        f"{reminders.describe_due(datetime.datetime.fromtimestamp(due), now)}: {message or 'timer'}"
        for _, message, due in pending
    ]
    return "Reminders set:\n" + "\n".join(lines)


def cancel_reminder(message=""):
    pending = memory.store().pending_reminders()
    if not pending:
        raise ToolError("There are no reminders to cancel.")
    if len(pending) == 1 and not message.strip():
        matches = pending
    else:
        matches = memory.best_matches(message or "", pending)
    if not matches:
        raise ToolError(f"I have no reminder about {message}.")
    if len(matches) > 1:
        names = "; ".join(row[1] or "timer" for row in matches)
        raise ToolError(f"Several reminders match: {names}. Which one should I cancel?")
    memory.store().finish_reminder(matches[0][0])
    return f"Cancelled the reminder: {matches[0][1] or 'timer'}."


# Volume, brightness and media

def _endpoint_volume():
    from pycaw.pycaw import AudioUtilities

    return AudioUtilities.GetSpeakers().EndpointVolume


def _percent(value):
    return max(0, min(100, int(value)))


def set_volume(percent):
    percent = _percent(percent)
    _endpoint_volume().SetMasterVolumeLevelScalar(percent / 100, None)
    return f"Volume set to {percent} percent."


def change_volume(amount):
    return set_volume(get_volume() + int(amount))


def get_volume():
    return round(_endpoint_volume().GetMasterVolumeLevelScalar() * 100)


def set_mute(muted):
    if isinstance(muted, str):
        muted = muted.strip().lower() in ("true", "yes", "1")
    _endpoint_volume().SetMute(1 if muted else 0, None)
    return "Muted." if muted else "Unmuted."


def _powershell(command):
    return subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        capture_output=True, text=True, timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def get_brightness():
    result = _powershell(
        "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness"
        " | Where-Object Active | Select-Object -First 1).CurrentBrightness"
    )
    return int(result.stdout.strip()) if result.stdout.strip().isdigit() else None


def set_brightness(percent):
    percent = _percent(percent)
    result = _powershell(
        "$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods"
        " -ErrorAction Stop | Select-Object -First 1;"
        f" Invoke-CimMethod -InputObject $m -MethodName WmiSetBrightness"
        f" -Arguments @{{Timeout=[uint32]1; Brightness=[byte]{percent}}} -ErrorAction Stop | Out-Null"
    )
    if result.returncode != 0 or get_brightness() != percent:
        raise ToolError("I could not change the brightness on this display.")
    return f"Brightness set to {percent} percent."


MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1}


def media_control(action):
    key = MEDIA_KEYS.get(action)
    if key is None:
        raise ToolError(f"Unknown media action {action}.")
    keyup = 0x0002
    ctypes.windll.user32.keybd_event(key, 0, 0, 0)
    ctypes.windll.user32.keybd_event(key, 0, keyup, 0)
    return f"Media {action.replace('_', ' ')} sent."


# Power

def lock_screen():
    ctypes.windll.user32.LockWorkStation()
    return "Screen locked."


POWER_ACTIONS = {
    "shutdown": (["shutdown", "/s", "/t", "30"], "Shutting down in 30 seconds."),
    "restart": (["shutdown", "/r", "/t", "30"], "Restarting in 30 seconds."),
    "sleep": (["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], "Going to sleep."),
}


def describe_power(action):
    if action not in POWER_ACTIONS:
        raise ToolError(f"Unknown power action {action}.")
    return f"{action.capitalize()} the laptop? Any unsaved work could be lost."


def power(action):
    command, message = POWER_ACTIONS[action]
    subprocess.run(command, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    return message


def cancel_shutdown():
    result = subprocess.run(
        ["shutdown", "/a"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW
    )
    if result.returncode != 0:
        raise ToolError("There is no shutdown to cancel.")
    return "Shutdown cancelled."


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[..., str]
    confirm: Optional[Callable[..., str]] = None
    untrusted: bool = False  # The result holds outside text, which must not lead to actions.

    def schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


NO_PARAMETERS = {"type": "object", "properties": {}}


def _location_parameters(description):
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": description},
            "location": {"type": "string", "description": "Where to look, such as C drive. "
                         "Leave this out unless the user said where. Never guess"},
        },
        "required": ["name"],
    }


TOOLS = {
    tool.name: tool
    for tool in [
        Tool("get_status", "Get the current time, date, battery, CPU and memory.", NO_PARAMETERS, get_status),
        Tool("open_app", "Open an installed application.", _string("name", "App name, such as Chrome"), open_app),
        Tool("close_app", "Close a running application.", _string("name", "App name, such as Chrome"),
             close_app, describe_close_app),
        Tool("open_website", "Open a website in the browser.", _string("url", "Website address"), open_website),
        Tool("search_web", "Look something up online to answer a question, such as news, facts or prices.",
             _string("query", "What to search for"), search_web, untrusted=True),
        Tool("open_web_search", "Open a search in the browser, only when the user asks to see it in the browser.",
             _string("query", "What to search for"), open_web_search),
        Tool("read_screen", "Read the text in the window the user is looking at. Use for questions like "
             "what's this error, what's on my screen or read this.", NO_PARAMETERS, read_screen, untrusted=True),
        Tool("open_folder", "Find and open any folder by name, such as MinGW, downloads, This PC or the D drive.",
             _location_parameters("Folder name"), open_folder),
        Tool("open_file", "Find and open any file by name, such as a document, photo or song.",
             _location_parameters("File name"), open_file),
        Tool("remember", "Save a lasting fact about the user, when asked to remember something or when "
             "they share their name, preferences, people or projects.",
             _string("fact", "The fact as a short sentence about the user"), remember),
        Tool("forget", "Delete something saved about the user.", _string("fact", "What to forget"),
             forget, describe_forget),
        Tool("recall_conversations", "Look through past conversations with the user.",
             {"type": "object",
              "properties": {
                  "keywords": {"type": "string", "description": "Words to look for"},
                  "days_ago": {"type": "integer", "description": "Only this day: 0 is today, 1 is yesterday"},
              }},
             recall_conversations, untrusted=True),
        Tool("set_reminder", "Set a reminder or timer. Give in_minutes, or give at.",
             {"type": "object",
              "properties": {
                  "message": {"type": "string", "description": "What to remind about. Empty for a plain timer"},
                  "in_minutes": {"type": "number", "description": "Minutes from now. Use 0.5 for 30 seconds"},
                  "at": {"type": "string", "description": "24-hour clock time, such as 21:00"},
                  "day": {"type": "string", "description": "today, tomorrow, a weekday or YYYY-MM-DD"},
              }},
             set_reminder),
        Tool("list_reminders", "List the reminders and timers that are set.", NO_PARAMETERS, list_reminders),
        Tool("cancel_reminder", "Cancel a reminder or timer.", _string("message", "Words from the reminder"),
             cancel_reminder),
        Tool("set_volume", "Set the speaker volume.", _integer({"description": "0 to 100"}, "percent"), set_volume),
        Tool("change_volume", "Turn the volume up or down. Use 10 or -10 unless told otherwise.",
             _integer({"description": "Positive is louder, negative is quieter"}, "amount"), change_volume),
        Tool("set_mute", "Mute or unmute the speakers.",
             {"type": "object", "properties": {"muted": {"type": "boolean"}}, "required": ["muted"]}, set_mute),
        Tool("set_brightness", "Set the screen brightness.", _integer({"description": "0 to 100"}, "percent"),
             set_brightness),
        Tool("media_control", "Control music or video that is playing.",
             {"type": "object",
              "properties": {"action": {"type": "string", "enum": list(MEDIA_KEYS)}},
              "required": ["action"]},
             media_control),
        Tool("lock_screen", "Lock the laptop screen.", NO_PARAMETERS, lock_screen),
        Tool("power", "Shut down, restart or sleep the laptop.",
             {"type": "object",
              "properties": {"action": {"type": "string", "enum": list(POWER_ACTIONS)}},
              "required": ["action"]},
             power, describe_power),
        Tool("cancel_shutdown", "Cancel a pending shutdown or restart.", NO_PARAMETERS, cancel_shutdown),
    ]
}


def greeting(returning=False):
    now = datetime.datetime.now()
    if 5 <= now.hour < 12:
        opening = "Good morning"
    elif 12 <= now.hour < 17:
        opening = "Good afternoon"
    elif 17 <= now.hour < 23:
        opening = "Good evening"
    else:
        opening = "Burning the midnight oil, I see"
    text = f"{opening}, {config.TITLE}. " + ("Welcome back. " if returning else "Jarvis online. ")
    text += f"It's {now.hour % 12 or 12}:{now:%M %p}. "
    battery = psutil.sensors_battery()
    if battery:
        text += f"Battery at {battery.percent:.0f} percent"
        text += " and charging. " if battery.power_plugged else ". "
    return text + "Say hey Jarvis whenever you need me."
