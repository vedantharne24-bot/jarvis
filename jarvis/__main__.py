"""Start Jarvis: python -m jarvis"""
import atexit
import faulthandler
import logging
import logging.handlers
import os
import shutil
import subprocess
import sys
import threading
import time

from . import config, instance


def setup_logging():
    config.LOGS.mkdir(exist_ok=True)
    # pythonw has no console, and some libraries print anyway.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.handlers.RotatingFileHandler(
                config.LOGS / "jarvis.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"
            ),
            logging.StreamHandler(sys.stdout),
        ],
    )
    # Every AI request and web search would otherwise be logged.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("primp").setLevel(logging.WARNING)


def record_failures(log):
    """Leaves a trace if Jarvis ever stops, because it has no console to show errors on."""
    faulthandler.enable(file=open(config.LOGS / "crash.log", "a"), all_threads=True)
    sys.excepthook = lambda *error: log.critical("Stopping on an unhandled error", exc_info=error)
    threading.excepthook = lambda args: log.error(
        "Error in thread %s", args.thread, exc_info=(args.exc_type, args.exc_value, args.exc_traceback)
    )
    atexit.register(log.info, "Exiting")


def ensure_ollama(log):
    import ollama

    for attempt in range(30):
        try:
            ollama.Client().list()
            return True
        except Exception:
            if attempt == 0 and shutil.which("ollama"):
                log.info("Starting Ollama")
                subprocess.Popen(
                    ["ollama", "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            time.sleep(2)
    return False


def main():
    setup_logging()
    log = logging.getLogger("jarvis")
    if not instance.claim("JarvisAssistant"):
        log.info("Jarvis is already running")
        return
    record_failures(log)
    (config.LOGS / "jarvis.pid").write_text(str(os.getpid()))
    log.info("Starting")

    import sounddevice as sd

    from . import reminders, session
    from .assistant import Assistant
    from .brain import Brain
    from .hearing import MicStalled, Microphone, Transcriber, WakeWord
    from .voice import Speaker

    if not ensure_ollama(log):
        log.error("Ollama is not responding. Jarvis will explain this when you speak to it.")

    speaker = Speaker()
    mic = Microphone()
    transcriber = Transcriber()
    brain = Brain(on_slow_action=lambda: speaker.start(f"One moment, {config.TITLE}."))
    assistant = Assistant(
        mic, WakeWord(transcriber), transcriber, brain, speaker, due_messages=reminders.due_messages
    )
    session.watch(assistant.request_greeting)
    assistant.request_greeting(returning=False)
    log.info("Ready")

    while True:
        try:
            mic.start()
            assistant.run()
        except (MicStalled, sd.PortAudioError) as error:
            # Normal after sleep or while a device is being reconnected.
            log.warning("Restarting microphone: %r", error)
            mic.stop()
            time.sleep(3)
        except Exception:
            log.exception("Unexpected error, restarting the listening loop")
            mic.stop()
            time.sleep(5)


if __name__ == "__main__":
    main()
