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
WHISPER_DEVICE = "auto"  # "auto" uses the graphics card when it can. "cpu" never does.
WHISPER_THREADS = 12  # Only used on the processor.
GPU_RETRY_SECONDS = 600.0
EXTRA_VOCABULARY = ["Jarvis"]  # Add names Jarvis keeps mishearing.
WAKE_INSTANT_SCORE = 0.9  # At or above this, Jarvis wakes without double-checking.
WAKE_THRESHOLD = 0.5  # The same, when speech recognition is on the slower processor.
WAKE_CANDIDATE_SCORE = 0.1  # At or above this, speech recognition checks for "Jarvis".
WAKE_PROMPT_SECONDS = 2.5  # Silence after the wake word before Jarvis says "Yes?".
LISTEN_TIMEOUT_SECONDS = 6.0
QUESTION_TIMEOUT_SECONDS = 9.0  # Longer when Jarvis has just asked you something.
END_OF_SPEECH_SECONDS = 0.9
MAX_UTTERANCE_SECONDS = 15.0
MIN_SPEECH_RMS = 15.0  # Below this the mic is only hearing its own hiss.
# When this share of the last 30 seconds held speech, the room is "busy": a TV or
# other people. Follow-ups then need the word "Jarvis", so it won't answer them.
BUSY_ROOM_SHARE = 0.25

# Voice. Other free voices: https://huggingface.co/rhasspy/piper-voices
PIPER_VOICE = MODELS / "piper" / "en_GB-alan-medium.onnx"

# Greeting.
MIN_LOCK_SECONDS = 10.0
RESUME_GAP_SECONDS = 60.0
GREETING_COOLDOWN_SECONDS = 60.0
QUIET_RETURN_SECONDS = 300.0  # Back within this long: no greeting at all.
BRIEFING_AWAY_SECONDS = 4 * 3600.0  # Away this long: the full briefing, not just a hello.
BATTERY_WARNINGS = (20, 10, 5)  # Jarvis speaks up at these percentages when unplugged.

# The on-screen arc reactor.
HUD_ENABLED = True
HUD_SIZE = 150
