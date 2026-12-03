"""Settings you may want to change."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
DB_PATH = ROOT / "data" / "jarvis.db"  # Memory, past conversations and reminders.

# How Jarvis addresses you.
TITLE = "sir"

# Brain. "llama3.2:latest" is smaller and faster but less capable.
OLLAMA_MODEL = "qwen3:8b"
OLLAMA_KEEP_ALIVE = "10m"  # Frees graphics memory after this long idle.
OLLAMA_NUM_CTX = 6144
HISTORY_MESSAGES = 20
MAX_FACTS_IN_PROMPT = 40

# How long to look for a folder or file before giving up.
FILE_SEARCH_SECONDS = 10.0
# Jarvis says "One moment" if an action takes longer than this.
SLOW_ACTION_SECONDS = 1.5

# Hearing.
WHISPER_MODEL = "small"
WHISPER_THREADS = 12
WAKE_THRESHOLD = 0.5  # At or above this, Jarvis wakes immediately.
WAKE_CANDIDATE_SCORE = 0.1  # At or above this, speech recognition checks for "Jarvis".
WAKE_PROMPT_SECONDS = 2.5  # Silence after the wake word before Jarvis says "Yes?".
LISTEN_TIMEOUT_SECONDS = 6.0
END_OF_SPEECH_SECONDS = 0.9
MAX_UTTERANCE_SECONDS = 15.0
MIN_SPEECH_RMS = 150.0

# Voice. Other free voices: https://huggingface.co/rhasspy/piper-voices
PIPER_VOICE = MODELS / "piper" / "en_GB-alan-medium.onnx"

# Greeting.
MIN_LOCK_SECONDS = 10.0
RESUME_GAP_SECONDS = 60.0
GREETING_COOLDOWN_SECONDS = 60.0
