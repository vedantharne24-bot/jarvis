"""Microphone, wake word, recording and speech recognition."""
import logging
import queue
import re
from collections import deque

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from openwakeword.model import Model

from . import config

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms, the size openWakeWord expects.
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE
TARGET_PEAK = 0.5
MAX_GAIN = 30.0
CONFIRM_WINDOW_FRAMES = 31  # About 2.5 seconds, enough to hold the whole phrase.
CONFIRM_DELAY_FRAMES = 6
CONFIRM_COOLDOWN_FRAMES = 12
WAKE_PHRASE = re.compile(r"\bj[ae]rv[ie]s", re.IGNORECASE)
NEAR_MISS_SCORE = 0.1  # Logged to help tune the wake word settings.
LOUD_FRAME_LOG_SECONDS = 30.0


class MicStalled(Exception):
    """No audio arrived, which usually means the device reset after sleep."""


class Microphone:
    def __init__(self):
        self._frames = queue.Queue()
        self._stream = None

    def start(self):
        self.stop()
        self.drain()
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            callback=lambda data, *_: self._frames.put(data[:, 0].copy()),
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def read(self, timeout=5.0):
        try:
            return self._frames.get(timeout=timeout)
        except queue.Empty:
            raise MicStalled() from None

    def drain(self):
        while not self._frames.empty():
            self._frames.get_nowait()


class WakeWord:
    """Two steps, because the wake word model scores real voices far lower than its
    training voices. A strong score counts at once. A weak score is only a candidate,
    which speech recognition must confirm by actually hearing "Jarvis"."""

    def __init__(self, transcriber=None):
        folder = config.MODELS / "wakeword"
        self._model = Model(
            wakeword_models=[str(folder / "hey_jarvis_v0.1.onnx")],
            inference_framework="onnx",
            melspec_model_path=str(folder / "melspectrogram.onnx"),
            embedding_model_path=str(folder / "embedding_model.onnx"),
        )
        self._transcriber = transcriber
        self._recent = deque(maxlen=CONFIRM_WINDOW_FRAMES)
        self._countdown = None
        self._cooldown = 0

    def detected(self, frame):
        score = max(self._model.predict(frame).values())
        self._recent.append(frame)
        if score >= NEAR_MISS_SCORE:
            log.info("Wake score %.2f, mic level %.0f", score, rms(frame))
        if score >= config.WAKE_THRESHOLD:
            self._countdown = None
            return True
        if self._cooldown > 0:
            self._cooldown -= 1
            return False
        if self._countdown is None:
            if score >= config.WAKE_CANDIDATE_SCORE:
                self._countdown = CONFIRM_DELAY_FRAMES  # Let you finish saying the phrase.
            return False
        self._countdown -= 1
        if self._countdown > 0:
            return False
        self._countdown = None
        self._cooldown = CONFIRM_COOLDOWN_FRAMES
        return self._confirm()

    def _confirm(self):
        if self._transcriber is None or max(rms(f) for f in self._recent) < config.MIN_SPEECH_RMS:
            return False
        return self._transcriber.heard_wake_word(np.concatenate(self._recent))

    def reset(self):
        self._model.reset()
        self._recent.clear()
        self._countdown = None
        self._cooldown = 0


def rms(frame):
    return float(np.sqrt(np.mean(np.square(frame.astype(np.float64)))))


class NoiseFloor:
    """Tracks room noise. Using the quietest moments keeps your own talking from
    raising the bar for what counts as speech."""

    def __init__(self):
        self._levels = deque(maxlen=150)
        self._loudest = 0.0
        self._frames_since_log = 0

    def add(self, frame):
        level = rms(frame)
        self._levels.append(level)
        self._loudest = max(self._loudest, level)
        self._frames_since_log += 1
        if self._frames_since_log * FRAME_SECONDS >= LOUD_FRAME_LOG_SECONDS:
            if self._loudest >= config.MIN_SPEECH_RMS / 3:
                log.info("Loudest mic level in the last %.0fs: %.0f", LOUD_FRAME_LOG_SECONDS, self._loudest)
            self._loudest = 0.0
            self._frames_since_log = 0

    @property
    def speech_threshold(self):
        floor = float(np.percentile(self._levels, 20)) if self._levels else 0.0
        return max(floor * 2.5, config.MIN_SPEECH_RMS)


def record_utterance(read_frame, threshold, preroll=(), timeout=None):
    """Record until the speaker pauses. Returns samples, or None if nobody spoke."""
    start_limit = int((timeout or config.LISTEN_TIMEOUT_SECONDS) / FRAME_SECONDS)
    end_limit = int(config.END_OF_SPEECH_SECONDS / FRAME_SECONDS)
    max_frames = int(config.MAX_UTTERANCE_SECONDS / FRAME_SECONDS)

    frames = list(preroll)
    loud_run = 0
    silent_run = 0
    started = False
    waited = 0
    while True:
        frame = read_frame()
        frames.append(frame)
        loud = rms(frame) >= threshold
        if started:
            silent_run = 0 if loud else silent_run + 1
            if silent_run >= end_limit or len(frames) >= max_frames:
                samples = np.concatenate(frames)
                log.info("Recorded %.1fs, peak %d, threshold %.0f",
                         samples.size / SAMPLE_RATE, np.abs(samples.astype(np.int32)).max(), threshold)
                return samples
        else:
            loud_run = loud_run + 1 if loud else 0
            started = loud_run >= 2
            waited += 1
            if not started and waited >= start_limit:
                return None
            if len(frames) > 8 and not started:
                frames.pop(0)  # Keep a little audio from before speech began.


def pick_language(probabilities):
    """Choose English or Hindi. Whisper's free choice mistook real speech for
    Malayalam and then stalled for 30 seconds on it. English wins close calls."""
    scores = dict(probabilities)
    return "hi" if scores.get("hi", 0.0) > 2 * scores.get("en", 0.0) else "en"


def normalize(samples):
    """Convert to floats and boost quiet audio, since this laptop's mic reads low."""
    audio = samples.astype(np.float32) / 32768.0
    peak = float(np.abs(audio).max())
    return audio * min(TARGET_PEAK / peak, MAX_GAIN) if peak > 0 else audio


class Transcriber:
    def __init__(self):
        self._model = WhisperModel(
            config.WHISPER_MODEL,
            device="cpu",  # Leaves the graphics card to the brain.
            compute_type="int8",
            cpu_threads=config.WHISPER_THREADS,
            download_root=str(config.MODELS / "whisper"),
            local_files_only=True,  # Already downloaded, so startup needs no internet.
        )

    def heard_wake_word(self, samples):
        segments, _ = self._model.transcribe(
            normalize(samples),
            language="en",
            vad_filter=True,
            beam_size=1,
            temperature=0.0,
            max_new_tokens=16,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text for s in segments).strip()
        log.info("Wake word check heard: %s", text)
        return bool(WAKE_PHRASE.search(text))

    def transcribe(self, samples):
        audio = normalize(samples)
        _, _, probabilities = self._model.detect_language(audio)
        language = pick_language(probabilities)
        segments, _ = self._model.transcribe(
            audio,
            language=language,
            vad_filter=True,
            beam_size=5,  # Considers more wordings, since real speech got misheard at 1.
            temperature=(0.0, 0.4),  # The default six retries are what made it stall.
            max_new_tokens=128,
            condition_on_previous_text=False,
            initial_prompt="Hey Jarvis.",
        )
        kept = [s.text for s in segments if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0]
        text = " ".join(kept).strip()
        log.info("Heard (%s): %s", language, text)
        return text
