"""Text to speech with Piper. Playback can be stopped mid-sentence."""
import logging
import threading

import numpy as np
import sounddevice as sd
from piper import PiperVoice

from . import config

log = logging.getLogger(__name__)
BLOCK_SAMPLES = 1024


class Speaker:
    def __init__(self):
        self._voice = PiperVoice.load(str(config.PIPER_VOICE))
        self._stop = threading.Event()
        self._thread = None

    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, text):
        """Begin speaking in the background."""
        self.stop()
        self._stop.clear()
        self._thread = threading.Thread(target=self._speak, args=(text,), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def wait(self):
        if self._thread is not None:
            self._thread.join()

    def chime(self):
        """Short tone that says "I heard the wake word"."""
        rate = 22050
        t = np.arange(int(rate * 0.12)) / rate
        tone = 0.15 * np.sin(2 * np.pi * 880 * t) * np.linspace(1, 0, t.size)
        try:
            sd.play(tone.astype(np.float32), rate)
        except sd.PortAudioError:
            log.exception("Could not play chime")

    def synthesize(self, text):
        """Yield (samples, sample_rate) one sentence at a time."""
        for chunk in self._voice.synthesize(text):
            yield chunk.audio_int16_array, chunk.sample_rate

    def _speak(self, text):
        try:
            stream = None
            for samples, rate in self.synthesize(text):
                if stream is None:
                    stream = sd.OutputStream(samplerate=rate, channels=1, dtype="int16")
                    stream.start()
                for i in range(0, len(samples), BLOCK_SAMPLES):
                    if self._stop.is_set():
                        stream.abort()
                        stream.close()
                        return
                    stream.write(samples[i : i + BLOCK_SAMPLES])
            if stream is not None:
                stream.stop()
                stream.close()
        except sd.PortAudioError:
            log.exception("Could not play speech")
