"""The main loop: wait for the wake word, listen, think, speak."""
import logging
import threading
import time
from collections import deque

from . import config, tools
from .hearing import NoiseFloor, record_utterance

log = logging.getLogger(__name__)
PREROLL_FRAMES = 8  # Keeps words you said while the wake word was being confirmed.
DUE_CHECK_SECONDS = 1.0


class Assistant:
    def __init__(self, mic, wake, transcriber, brain, speaker, due_messages=list):
        self.due_messages = due_messages
        self._next_due_check = 0.0
        self.mic = mic
        self.wake = wake
        self.transcriber = transcriber
        self.brain = brain
        self.speaker = speaker
        self.noise = NoiseFloor()
        self._recent = deque(maxlen=PREROLL_FRAMES)
        self._greet = threading.Event()
        self._greet_returning = False

    def request_greeting(self, returning=True):
        """Safe to call from another thread."""
        self._greet_returning = returning
        self._greet.set()

    def step(self):
        """Handle one microphone frame while idle."""
        if self._greet.is_set():
            self._greet.clear()
            if self.speak(tools.greeting(self._greet_returning)):
                self.conversation()
            return
        if time.monotonic() >= self._next_due_check:
            self._next_due_check = time.monotonic() + DUE_CHECK_SECONDS
            for message in self.due_messages():
                if self.speak(message):
                    self.conversation()
        frame = self.mic.read()
        self.noise.add(frame)
        self._recent.append(frame)
        if self.wake.detected(frame):
            log.info("Wake word detected")
            self.speaker.chime()
            self.conversation()

    def run(self):
        while True:
            self.step()

    def conversation(self):
        """Keep talking without the wake word until you stop responding."""
        threading.Thread(target=self.brain.warm_up, daemon=True).start()
        preroll = list(self._recent)
        self._recent.clear()
        threshold = self.noise.speech_threshold
        samples = record_utterance(
            self.mic.read, threshold, preroll, timeout=config.WAKE_PROMPT_SECONDS
        )
        if samples is None:
            self.speak(f"Yes, {config.TITLE}?")
            samples = record_utterance(self.mic.read, threshold)

        # Only apologise when you were clearly talking to Jarvis. In a follow-up,
        # unclear audio is probably just noise in the room, so the chat ends quietly.
        directed = True
        while samples is not None:
            self.wake.reset()
            text = self.transcriber.transcribe(samples)
            if text:
                self.speak(self.brain.respond(text))
            elif directed:
                self.speak(f"Sorry, {config.TITLE}, I didn't catch that.")
            else:
                break
            directed = False
            samples = record_utterance(self.mic.read, threshold)
        log.info("Conversation ended")
        self.mic.drain()
        self.wake.reset()

    def speak(self, text):
        """Say something, listening for the wake word. Returns True if interrupted."""
        log.info("Saying: %s", text)
        self.mic.drain()
        self.wake.reset()
        self.speaker.start(text)
        interrupted = False
        while self.speaker.busy:
            if self.wake.detected(self.mic.read()):
                log.info("Interrupted by wake word")
                self.speaker.stop()
                self.speaker.chime()
                interrupted = True
                break
        # Discard any of Jarvis's own voice still in the buffer.
        self.mic.drain()
        self.wake.reset()
        return interrupted
