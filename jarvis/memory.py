"""Everything Jarvis keeps between restarts. It stays in one file on this laptop."""
import datetime
import re
import sqlite3
import time

from . import config

STOP_WORDS = {
    "a", "an", "the", "that", "this", "these", "those", "i", "me", "my", "mine", "you", "your",
    "is", "am", "are", "was", "were", "to", "of", "for", "on", "in", "at", "and", "or", "it",
    "about", "we", "did", "do", "have", "has", "had", "remember", "forget", "remind", "reminder",
    # Words that describe the question rather than the topic, as in "what did we talk about earlier?"
    "what", "when", "earlier", "before", "ago", "last", "time", "today", "yesterday", "talk", "talked",
    "talking", "said", "say", "told", "tell", "discuss", "discussed", "conversation", "conversations",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, text TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, at REAL NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY, message TEXT NOT NULL, due REAL NOT NULL, done INTEGER NOT NULL DEFAULT 0
);
"""
MAX_TURNS_SEARCHED = 5000


def keywords(text):
    return {word for word in re.findall(r"[\w']+", text.lower()) if word not in STOP_WORDS}


def best_matches(query, rows):
    """Rows (id, text, ...) sharing the most words with the query, needing at least half of them."""
    wanted = keywords(query)
    if not wanted:
        return []
    scored = [(len(wanted & keywords(row[1])), row) for row in rows]
    top = max((score for score, _ in scored), default=0)
    if top == 0 or top < len(wanted) / 2:
        return []
    return [row for score, row in scored if score == top]


class Store:
    def __init__(self, path):
        if path != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.executescript(SCHEMA)

    # Facts

    def add_fact(self, text):
        """Returns False if this exact fact is already known."""
        text = text.strip()
        if any(existing.lower() == text.lower() for _, existing in self.facts()):
            return False
        with self._db:
            self._db.execute("INSERT INTO facts (text, created) VALUES (?, ?)", (text, time.time()))
        return True

    def facts(self, limit=None):
        """Oldest first, keeping the most recent when limited."""
        rows = self._db.execute("SELECT id, text FROM facts ORDER BY id DESC LIMIT ?", (limit or -1,)).fetchall()
        return rows[::-1]

    def find_facts(self, query):
        return best_matches(query, self.facts())

    def delete_facts(self, ids):
        with self._db:
            self._db.executemany("DELETE FROM facts WHERE id = ?", [(i,) for i in ids])

    # Past conversations

    def add_turn(self, role, text):
        with self._db:
            self._db.execute("INSERT INTO turns (at, role, text) VALUES (?, ?, ?)", (time.time(), role, text))

    def search_turns(self, query="", days_ago=None, limit=6, now=None):
        """The best keyword matches, or the most recent turns, returned oldest first."""
        sql = "SELECT id, text, at, role FROM turns"
        arguments = []
        if days_ago is not None:
            today = datetime.datetime.fromtimestamp(now or time.time()).date()
            day = today - datetime.timedelta(days=int(days_ago))
            start = datetime.datetime.combine(day, datetime.time()).timestamp()
            sql += " WHERE at >= ? AND at < ?"
            arguments = [start, start + 86400]
        rows = self._db.execute(sql + " ORDER BY id DESC LIMIT ?", (*arguments, MAX_TURNS_SEARCHED)).fetchall()
        wanted = keywords(query)
        if wanted:
            scored = [(len(wanted & keywords(row[1])), row) for row in rows]
            rows = [row for score, row in sorted(scored, key=lambda s: -s[0]) if score > 0]
        return sorted(rows[:limit], key=lambda row: row[0])

    # Reminders

    def add_reminder(self, message, due):
        with self._db:
            return self._db.execute("INSERT INTO reminders (message, due) VALUES (?, ?)", (message, due)).lastrowid

    def pending_reminders(self):
        return self._db.execute(
            "SELECT id, message, due FROM reminders WHERE done = 0 ORDER BY due"
        ).fetchall()

    def due_reminders(self, now):
        return self._db.execute(
            "SELECT id, message, due FROM reminders WHERE done = 0 AND due <= ? ORDER BY due", (now,)
        ).fetchall()

    def finish_reminder(self, reminder_id):
        with self._db:
            self._db.execute("UPDATE reminders SET done = 1 WHERE id = ?", (reminder_id,))


_store = None


def store():
    global _store
    if _store is None:
        _store = Store(config.DB_PATH)
    return _store
