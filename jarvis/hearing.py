"""Microphone, speech detection, wake word and speech recognition."""
import logging
import os
import queue
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime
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

VAD_CHUNK = 640  # Two per frame. Smaller chunks made the model miss quiet speech.
VAD_NOISE_TARGET = 50.0  # A quiet room is boosted until its background noise sits here.
VAD_MAX_GAIN = 30.0
VAD_START = 0.5
VAD_CONTINUE = 0.35
FLOOR_FRAMES = 150  # 12 seconds.
ROOM_FRAMES = 375  # 30 seconds.
MIC_REPORT_FRAMES = 7500  # 10 minutes.

WINDOW_FRAMES = 38  # About 3 seconds: the wake phrase plus the first words after it.
CONFIRM_FRAMES = 31
CONFIRM_DELAY_FRAMES = 6
CONFIRM_COOLDOWN_FRAMES = 12
BURST_MIN_FRAMES = 3  # Anything shorter (0.24 s) can't hold the phrase.
BURST_ENDED_FRAMES = 4  # A pause this long (0.3 s) ends a burst of speech.
BURST_CHECK_FRAMES = 18  # A burst still going after 1.4 s is checked without waiting.
BURST_RECHECK_FRAMES = 10  # New speech needed before a burst is checked again.
BURST_LEAD_FRAMES = 8  # Audio kept from just before a burst, so its first word is whole.
MAX_CHECK_GAP_FRAMES = 75  # In a room full of talk, checks back off to one every 6 seconds.
NEAR_MISS_SCORE = 0.1  # Logged to help tune the wake word settings.

_NAME = r"\b(?:j|ch)[ae]r?[vw][ie]s(?:h)?\b"
_NAME_HINDI = "जार्?विस|जर्विस"
WAKE_PHRASE = re.compile(f"(?:{_NAME}|{_NAME_HINDI})", re.IGNORECASE)
ADDRESS = re.compile(
    rf"(?:\b(?:hey|hi|hello|ok|okay|yo)\b[\s,.!]*|(?:हे|अरे)\s*)?(?:{_NAME}|{_NAME_HINDI})[\s,.!?।]*",
    re.IGNORECASE,
)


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


def rms(frame):
    return float(np.sqrt(np.mean(np.square(frame.astype(np.float64)))))


class SpeechDetector:
    """Says whether each frame holds speech, whatever its volume.

    A fixed loudness threshold used to do this job, and it ignored you completely
    whenever your voice reached the mic quietly. This uses a small speech model
    instead, and boosts quiet rooms first so a soft voice still registers."""

    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(config.MODELS / "wakeword" / "silero_vad.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self._levels = deque(maxlen=FLOOR_FRAMES)
        self._room = deque(maxlen=ROOM_FRAMES)
        self._loudest = 0.0
        self._speech_frames = 0
        self._frames = 0
        self.reset()

    def reset(self):
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._speaking = False

    @property
    def floor(self):
        """Background noise level. The quietest moments, so talking doesn't raise it."""
        return float(np.percentile(self._levels, 20)) if self._levels else 0.0

    def is_speech(self, frame):
        level = rms(frame)
        self._levels.append(level)
        floor = self.floor
        gain = min(max(VAD_NOISE_TARGET / max(floor, 1.0), 1.0), VAD_MAX_GAIN)
        audio = np.clip(frame.astype(np.float32) * gain, -32768, 32767) / 32768.0
        probability = 0.0
        for start in range(0, len(audio), VAD_CHUNK):
            output, self._h, self._c = self._session.run(
                None,
                {"input": audio[None, start : start + VAD_CHUNK], "h": self._h, "c": self._c, "sr": self._rate},
            )
            probability = max(probability, float(output[0][0]))
        needed = VAD_CONTINUE if self._speaking else VAD_START
        self._speaking = probability >= needed and level >= max(floor * 1.5, config.MIN_SPEECH_RMS)
        self._room.append(self._speaking)
        self._report(level)
        return self._speaking

    def room_activity(self, skip_frames=WINDOW_FRAMES):
        """Share of the last 30 seconds that held speech, leaving out the newest few
        seconds, which are you saying the wake phrase."""
        flags = list(self._room)[: max(len(self._room) - skip_frames, 0)]
        return sum(flags) / len(flags) if len(flags) >= 60 else 0.0

    def _report(self, level):
        self._loudest = max(self._loudest, level)
        self._speech_frames += self._speaking
        self._frames += 1
        if self._frames >= MIC_REPORT_FRAMES:
            log.info(
                "Mic check: background %.0f, loudest %.0f, speech %d%% of the last 10 minutes",
                self.floor, self._loudest, 100 * self._speech_frames / self._frames,
            )
            self._loudest = 0.0
            self._speech_frames = 0
            self._frames = 0


class WakeWord:
    """Three ways to wake, because the ready-made "Hey Jarvis" model is erratic with
    real voices: it scored the same person 0.99 one day and under 0.1 the next.

    1. A very high score from that model wakes at once.
    2. A weak score is a candidate: speech recognition must hear "Jarvis" in it.
    3. Any fresh burst of speech is checked the same way, so a low score can't make
       Jarvis deaf. This needs speech recognition on the graphics card to be quick
       enough, and backs off when the room is full of talk."""

    def __init__(self, transcriber=None, detector=None):
        folder = config.MODELS / "wakeword"
        self._model = Model(
            wakeword_models=[str(folder / "hey_jarvis_v0.1.onnx")],
            inference_framework="onnx",
            melspec_model_path=str(folder / "melspectrogram.onnx"),
            embedding_model_path=str(folder / "embedding_model.onnx"),
        )
        self._transcriber = transcriber
        self.detector = detector or SpeechDetector()
        self._recent = deque(maxlen=WINDOW_FRAMES)
        self._flags = deque(maxlen=WINDOW_FRAMES)
        self._heard = None
        self._fails = 0
        self._next_check = 0
        self._frame = 0
        self._clear()

    def _clear(self):
        self._countdown = None
        self._cooldown = 0
        self._burst = 0
        self._burst_age = 0
        self._gap = BURST_ENDED_FRAMES
        self._checked_at = None

    def reset(self):
        self._model.reset()
        self.detector.reset()
        self._recent.clear()
        self._flags.clear()
        self._clear()

    def take_heard(self):
        """The audio that woke Jarvis, so words said straight after the name aren't lost."""
        heard, self._heard = self._heard, None
        return heard

    @property
    def _fast(self):
        return self._transcriber is not None and getattr(self._transcriber, "fast", False)

    def detected(self, frame, speaking=False):
        """Feed every mic frame through here. `speaking` means Jarvis itself is talking,
        when only the wake word model is trusted to start a check."""
        self._frame += 1
        speech = self.detector.is_speech(frame)
        score = max(self._model.predict(frame).values())
        self._recent.append(frame)
        self._flags.append(speech)
        if score >= NEAR_MISS_SCORE:
            log.info("Wake score %.2f", score)
        instant = config.WAKE_INSTANT_SCORE if self._fast else config.WAKE_THRESHOLD
        if score >= instant:
            return self._wake("score %.2f" % score)
        if self._candidate(score):
            return True
        return not speaking and self._fast and self._burst_check(speech)

    def _candidate(self, score):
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
        return self._check(CONFIRM_FRAMES, "candidate")

    def _burst_check(self, speech):
        if speech:
            if self._gap >= BURST_ENDED_FRAMES:
                self._burst = 0
                self._burst_age = 0
                self._checked_at = None
            self._burst += 1
            self._gap = 0
        else:
            self._gap += 1
            if self._gap == ROOM_FRAMES:
                self._fails = 0  # The room went quiet, so stop backing off.
        if self._burst == 0:
            return False
        self._burst_age += 1
        ended = self._gap >= BURST_ENDED_FRAMES
        if self._checked_at is None:
            fresh = self._burst_age
            due = self._burst >= BURST_MIN_FRAMES and (ended or fresh >= BURST_CHECK_FRAMES)
        else:
            # Speech that carries on, like a TV, is looked at again every few seconds.
            fresh = self._burst_age - self._checked_at
            due = fresh >= (BURST_RECHECK_FRAMES if ended else WINDOW_FRAMES)
        if due and self._frame >= self._next_check:
            if self._check(fresh + BURST_LEAD_FRAMES, "speech"):
                return True
        if ended:
            self._burst = 0
        return False

    def _check(self, frames, reason):
        """Ask speech recognition whether the last few seconds contain "Jarvis"."""
        self._cooldown = CONFIRM_COOLDOWN_FRAMES
        self._checked_at = self._burst_age
        count = min(frames, len(self._recent))
        if self._transcriber is None or not any(list(self._flags)[-count:]):
            return False
        if self._transcriber.heard_wake_word(np.concatenate(list(self._recent)[-count:])):
            return self._wake(reason)
        self._fails += 1
        self._next_check = self._frame + min(CONFIRM_COOLDOWN_FRAMES * self._fails, MAX_CHECK_GAP_FRAMES)
        return False

    def _wake(self, reason):
        log.info("Woke by %s", reason)
        self._heard = np.concatenate(list(self._recent))
        self._fails = 0
        self._next_check = 0
        self._clear()
        return True


def record_utterance(read_frame, is_speech, preroll=None, timeout=None, on_level=None):
    """Record until the speaker pauses. Returns samples, or None if nobody spoke.

    `preroll` is audio already heard, such as the wake phrase. New speech must follow
    it, or the result is still None."""
    start_limit = int((timeout or config.LISTEN_TIMEOUT_SECONDS) / FRAME_SECONDS)
    end_limit = int(config.END_OF_SPEECH_SECONDS / FRAME_SECONDS)
    max_frames = int(config.MAX_UTTERANCE_SECONDS / FRAME_SECONDS)

    frames = []
    lately = deque(maxlen=5)
    started = False
    waited = 0
    quiet = 0
    while True:
        frame = read_frame()
        frames.append(frame)
        speech = is_speech(frame)
        if on_level is not None:
            on_level(rms(frame))
        if started:
            quiet = 0 if speech else quiet + 1
            if quiet >= end_limit or len(frames) >= max_frames:
                break
        else:
            waited += 1
            lately.append(speech)
            started = sum(lately) >= 3
            if not started:
                if waited >= start_limit:
                    return None
                if preroll is None and len(frames) > 8:
                    frames.pop(0)  # Keep a little audio from before speech began.
    if preroll is not None:
        frames.insert(0, preroll)
    samples = np.concatenate(frames)
    log.info("Recorded %.1fs, peak %d", samples.size / SAMPLE_RATE, np.abs(samples.astype(np.int32)).max())
    return samples


def split_address(text, after_wake=False):
    """Separate "Hey Jarvis" from what was asked. Returns (addressed, request).

    After the wake word, anything before the name is whatever the room was saying,
    so it is dropped. Otherwise "What's the time, Jarvis?" keeps its question."""
    match = ADDRESS.search(text)
    if match is None:
        return False, text.strip()
    request = ADDRESS.sub(" ", text[match.end():]).strip(" ,")
    if not request and not after_wake:
        request = text[: match.start()].strip(" ,")
    request = re.sub(r"\s+", " ", request)
    return True, request[:1].upper() + request[1:]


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


def _add_gpu_libraries():
    """Let Windows find the NVIDIA libraries that pip installed."""
    for folder in Path(sys.prefix, "Lib", "site-packages", "nvidia").glob("*/bin"):
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ.get('PATH', '')}"


class Transcriber:
    """Speech recognition. On the graphics card it answers in about half a second.
    On the processor the same job took 7 to 10 seconds in everyday use, so that is
    only the fallback for when the graphics card is unavailable or full."""

    def __init__(self):
        self.fast = False
        self._retry_gpu_at = None
        self._vocabulary = None
        self._model = self._load()

    def _load(self):
        if config.WHISPER_DEVICE != "cpu":
            try:
                model = self._load_gpu()
                self.fast = True
                return model
            except Exception as error:
                log.warning("Speech recognition can't use the graphics card (%s). Using the processor.", error)
                self._retry_gpu_at = time.monotonic() + config.GPU_RETRY_SECONDS
        return self._load_cpu()

    def _load_gpu(self):
        _add_gpu_libraries()
        model = WhisperModel(
            config.WHISPER_MODEL,
            device="cuda",
            compute_type="int8_float16",
            download_root=str(config.MODELS / "whisper"),
            local_files_only=True,  # Already downloaded, so startup needs no internet.
        )
        # The first run loads the rest of the NVIDIA libraries, so do it now, not mid-sentence.
        segments, _ = model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")
        list(segments)
        return model

    def _load_cpu(self):
        return WhisperModel(
            config.WHISPER_MODEL,
            device="cpu",
            compute_type="int8",
            cpu_threads=config.WHISPER_THREADS,
            download_root=str(config.MODELS / "whisper"),
            local_files_only=True,
        )

    def restore_gpu(self):
        """After a fallback, try the graphics card again once in a while."""
        if self.fast or self._retry_gpu_at is None or time.monotonic() < self._retry_gpu_at:
            return
        try:
            model = self._load_gpu()
        except Exception:
            self._retry_gpu_at = time.monotonic() + config.GPU_RETRY_SECONDS
            return
        self._model, self.fast, self._retry_gpu_at = model, True, None
        log.info("Speech recognition is back on the graphics card")

    def _run(self, work):
        try:
            return work(self._model)
        except Exception as error:
            if not self.fast:
                raise
            log.warning("Speech recognition failed on the graphics card (%s). Using the processor.", error)
            self.fast = False
            self._retry_gpu_at = time.monotonic() + config.GPU_RETRY_SECONDS
            self._model = self._load_cpu()
            return work(self._model)

    def heard_wake_word(self, samples):
        def work(model):
            segments, _ = model.transcribe(
                normalize(samples),
                language="en",
                vad_filter=True,
                beam_size=1,
                temperature=0.0,
                max_new_tokens=16,
                condition_on_previous_text=False,
            )
            return " ".join(s.text for s in segments).strip()

        text = self._run(work)
        found = bool(WAKE_PHRASE.search(text))
        # What the room says stays out of the log unless it was meant for Jarvis.
        if found:
            log.info("Wake word check heard: %s", text)
        return found

    def transcribe(self, samples):
        audio = normalize(samples)

        def work(model):
            _, _, probabilities = model.detect_language(audio)
            language = pick_language(probabilities)
            segments, _ = model.transcribe(
                audio,
                language=language,
                vad_filter=True,
                beam_size=5,  # Considers more wordings, since real speech got misheard at 1.
                temperature=(0.0, 0.4),  # The default six retries are what made it stall.
                max_new_tokens=128,
                condition_on_previous_text=False,
                initial_prompt="Hey Jarvis.",
                hotwords=self._hotwords(),
            )
            kept = [s.text for s in segments if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0]
            return language, " ".join(kept).strip()

        started = time.monotonic()
        language, text = self._run(work)
        log.info("Heard (%s, %.1fs): %s", language, time.monotonic() - started, text)
        return text

    def _hotwords(self):
        """Names Whisper would otherwise spell by ear: "MinGW" came out as "Minjew W"."""
        if self._vocabulary is None:
            from . import files

            try:
                names = [*config.EXTRA_VOCABULARY, *files.spoken_names()]
            except OSError:
                names = list(config.EXTRA_VOCABULARY)
            self._vocabulary = ", ".join(dict.fromkeys(names))
        return self._vocabulary or None
