"""Finds folders and files by spoken name, which is often imprecise."""
import difflib
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import psutil

from . import config
from .errors import ToolError

SKIP_FOLDERS = {
    "windows", "windows.old", "appdata", "programdata", "recovery", "perflogs", "system volume information",
    "node_modules", ".git", "__pycache__", ".venv", "venv", "site-packages",
}
OPEN_SCORE = 0.8  # Below this it's only a guess, so Jarvis asks instead of opening it.
MIN_SCORE = 0.55


@dataclass
class Match:
    path: str
    score: float
    depth: int
    is_folder: bool


@dataclass
class SearchResult:
    matches: list
    complete: bool


def known_folders():
    home = Path.home()
    return {
        "home": home,
        "desktop": home / "Desktop",
        "documents": home / "Documents",
        "downloads": home / "Downloads",
        "music": home / "Music",
        "pictures": home / "Pictures",
        "videos": home / "Videos",
    }


def _squash(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def score_name(wanted, candidate):
    """How well a name on disk matches what was asked for, from 0 to 1."""
    target = _squash(wanted)
    if not target:
        return 0.0
    names = {_squash(candidate), _squash(Path(candidate).stem)}
    if target in names:
        return 1.0
    wanted_words = re.findall(r"[a-z0-9]+", wanted.lower())
    candidate_words = set(re.findall(r"[a-z0-9]+", candidate.lower()))
    if len(target) >= 2 and all(word in candidate_words for word in wanted_words):
        return 0.9
    if len(target) >= 3 and any(name.startswith(target) for name in names):
        return 0.85
    if len(target) >= 4 and any(target in name for name in names):
        return 0.7
    best = 0.0
    for name in names:
        if abs(len(name) - len(target)) <= 3:
            best = max(best, difflib.SequenceMatcher(None, target, name).ratio())
    if best >= 0.9:
        return best * 0.9  # Nearly identical: a small mishearing, safe to open.
    return best * 0.75 if best >= 0.75 else 0.0


def default_roots():
    drives = [p.mountpoint for p in psutil.disk_partitions() if "fixed" in p.opts]
    return [str(Path.home()), *drives]


def search(name, kind="any", roots=None, budget=None):
    """Search outward from the roots, nearest first, until a good match or time runs out."""
    budget = config.FILE_SEARCH_SECONDS if budget is None else budget
    started = time.monotonic()
    roots = default_roots() if roots is None else roots
    queue = deque((root, 0) for root in roots)
    seen = {os.path.normcase(root) for root in roots}
    matches = []
    good_depth = None
    complete = True
    while queue:
        if time.monotonic() - started > budget:
            complete = False
            break
        folder, depth = queue.popleft()
        if good_depth is not None and depth > good_depth + 1:
            break
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        is_folder = entry.is_dir(follow_symlinks=False)
                        # "$" and "." mark system and settings folders, not your own things.
                        if entry.name.startswith(("$", ".")) or (is_folder and entry.is_junction()):
                            continue
                    except OSError:
                        continue
                    if is_folder:
                        if entry.name.lower() in SKIP_FOLDERS:
                            continue
                        key = os.path.normcase(entry.path)
                        if key not in seen:
                            seen.add(key)
                            queue.append((entry.path, depth + 1))
                    if kind == "folder" and not is_folder or kind == "file" and is_folder:
                        continue
                    score = score_name(name, entry.name)
                    if score >= MIN_SCORE:
                        matches.append(Match(entry.path, score, depth, is_folder))
                        if score >= OPEN_SCORE and good_depth is None:
                            good_depth = depth
        except OSError:
            pass
    matches.sort(key=lambda m: (-m.score, m.depth, len(m.path)))
    return SearchResult(matches, complete)


def clean_place(text):
    """"my downloads folder" becomes "downloads"."""
    return re.sub(r"\b(my|the|folder|directory)\b", "", (text or "").lower()).strip()


def drive_root(text):
    """"C drive", "c:" or a lone "C" becomes "C:\\". Anything else gives None."""
    drive = re.fullmatch(r"([a-z])(:\\?|\s*drive)?", clean_place(text))
    if not drive:
        return None
    root = f"{drive.group(1).upper()}:\\"
    if Path(root).exists():
        return root
    if drive.group(2):
        raise ToolError(f"There is no {drive.group(1).upper()} drive on this laptop.")
    return None  # A lone letter may just be a folder's name.


def resolve_location(location):
    """Turn "C drive", "downloads" or "my DSA folder" into folders to search."""
    if not location or not location.strip():
        return None
    # Drives are checked before real paths, because Windows reads a bare "C:" as the current folder.
    root = drive_root(location)
    if root:
        return [root]
    if Path(location.strip()).is_dir():
        return [location.strip()]
    cleaned = clean_place(location)
    known = known_folders().get(cleaned)
    if known is not None and known.exists():
        return [str(known)]
    found = search(cleaned, kind="folder", budget=config.FILE_SEARCH_SECONDS / 3).matches
    if found and found[0].score >= OPEN_SCORE:
        return [found[0].path]
    raise ToolError(f"I could not find a place called {location}.")


COMMON_NAMES = {
    "desktop", "documents", "downloads", "music", "pictures", "videos", "users", "apps", "drivers",
    "program files", "program files (x86)", "new folder", "onedrive", "contacts", "favorites", "links",
    "saved games", "searches", "source", "3d objects",
}


HIDDEN_OR_SYSTEM = 0x2 | 0x4


def spoken_names(limit=40):
    """Folder names you might say aloud, so speech recognition can spell them.
    Drives come first: that is where your own project folders live."""
    roots = default_roots()
    names = []
    for root in [*roots[1:], roots[0]]:
        try:
            with os.scandir(root) as entries:
                for entry in sorted(entries, key=lambda e: e.name.lower()):
                    name = entry.name
                    if (
                        4 <= len(name) <= 24
                        and re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]*", name)
                        and name.lower() not in SKIP_FOLDERS | COMMON_NAMES
                        and name not in names
                        and entry.is_dir(follow_symlinks=False)
                        and not entry.is_junction()
                        and not entry.stat(follow_symlinks=False).st_file_attributes & HIDDEN_OR_SYSTEM
                    ):
                        names.append(name)
        except OSError:
            pass
    return names[:limit]
