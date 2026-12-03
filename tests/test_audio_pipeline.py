"""Feeds Jarvis's own synthesized voice through the real models, with no mic or speakers."""
from math import gcd

import numpy as np
import pytest
from scipy.signal import resample_poly

from jarvis.assistant import Assistant
from jarvis.hearing import FRAME_SAMPLES, SAMPLE_RATE, Transcriber, WakeWord
from jarvis.voice import Speaker


@pytest.fixture(scope="module")
def speaker():
    return Speaker()


@pytest.fixture(scope="module")
def transcriber():
    return Transcriber()


def speech_at_16k(speaker, text):
    parts = []
    for samples, rate in speaker.synthesize(text):
        divisor = gcd(rate, SAMPLE_RATE)
        parts.append(resample_poly(samples.astype(np.float32), SAMPLE_RATE // divisor, rate // divisor))
    return np.concatenate(parts).astype(np.int16)


def split_frames(samples):
    silence = np.zeros(SAMPLE_RATE, dtype=np.int16)
    audio = np.concatenate([silence, samples, silence])
    return [audio[i : i + FRAME_SAMPLES] for i in range(0, len(audio) - FRAME_SAMPLES, FRAME_SAMPLES)]


def test_wake_word_fires_on_hey_jarvis_only(speaker):
    wake = WakeWord()
    assert any(wake.detected(f) for f in split_frames(speech_at_16k(speaker, "Hey Jarvis.")))
    wake.reset()
    other = "The weather is lovely today, and I am going for a walk."
    assert not any(wake.detected(f) for f in split_frames(speech_at_16k(speaker, other)))


class ScriptedScores:
    """Stands in for the wake word model with chosen scores."""

    def __init__(self, scores):
        self.scores = list(scores)

    def predict(self, frame):
        return {"hey_jarvis": self.scores.pop(0)}

    def reset(self):
        pass


class WakeCheck:
    def __init__(self, heard):
        self.heard = heard
        self.calls = 0

    def heard_wake_word(self, samples):
        self.calls += 1
        return self.heard


def run_scores(scores, check, level=2000):
    wake = WakeWord(check)
    wake._model = ScriptedScores(scores)
    frame = np.full(FRAME_SAMPLES, level, dtype=np.int16)
    return [wake.detected(frame) for _ in scores]


WEAK_HIT = [0.0, 0.3] + [0.0] * 6


def test_weak_score_wakes_only_when_jarvis_is_confirmed():
    confirmed = run_scores(WEAK_HIT, WakeCheck(True))
    assert confirmed == [False] * 7 + [True]
    assert not any(run_scores(WEAK_HIT, WakeCheck(False)))


def test_strong_score_wakes_without_a_check():
    check = WakeCheck(False)
    assert run_scores([0.0, 0.7], check) == [False, True]
    assert check.calls == 0


def test_scores_below_candidate_never_run_a_check():
    check = WakeCheck(True)
    assert not any(run_scores([0.05] * 30, check))
    assert check.calls == 0


def test_faint_audio_never_runs_a_check():
    check = WakeCheck(True)
    assert not any(run_scores(WEAK_HIT, check, level=20))
    assert check.calls == 0


def test_failed_check_is_not_repeated_immediately():
    check = WakeCheck(False)
    run_scores([0.3] * 15, check)
    assert check.calls == 1


@pytest.mark.parametrize("text, expected", [
    ("Hey Jarvis.", True),
    ("Hey Travis, how are you doing today?", False),
    ("The jar is on the service table.", False),
])
def test_wake_word_check_listens_for_jarvis(speaker, transcriber, text, expected):
    assert transcriber.heard_wake_word(speech_at_16k(speaker, text)) is expected


def test_wake_word_check_ignores_silence(transcriber):
    assert transcriber.heard_wake_word(np.zeros(SAMPLE_RATE * 2, dtype=np.int16)) is False


def test_transcription(speaker):
    text = Transcriber().transcribe(speech_at_16k(speaker, "Please open the calculator."))
    assert "calculator" in text.lower()


class FakeMic:
    """Plays prepared frames, then silence."""

    def __init__(self, frames=()):
        self.frames = list(frames)

    def read(self, timeout=5.0):
        return self.frames.pop(0) if self.frames else np.zeros(FRAME_SAMPLES, dtype=np.int16)

    def drain(self):
        pass


class FakeSpeaker:
    def __init__(self, busy_reads=0):
        self.said = []
        self.busy_reads = busy_reads
        self.stopped = False

    @property
    def busy(self):
        self.busy_reads -= 1
        return not self.stopped and self.busy_reads >= 0

    def start(self, text):
        self.said.append(text)

    def stop(self):
        self.stopped = True

    def chime(self):
        pass


class FakeBrain:
    def __init__(self):
        self.heard = []

    def warm_up(self):
        pass

    def respond(self, text):
        self.heard.append(text)
        return "Eighty percent."


def test_wake_word_then_command_then_reply(speaker, transcriber):
    frames = split_frames(speech_at_16k(speaker, "Hey Jarvis."))
    frames += split_frames(speech_at_16k(speaker, "What is my battery at?"))
    mic, brain, voice = FakeMic(frames), FakeBrain(), FakeSpeaker()
    assistant = Assistant(mic, WakeWord(), transcriber, brain, voice)
    while mic.frames:
        assistant.step()
    assert len(brain.heard) == 1
    assert "battery" in brain.heard[0].lower()
    assert voice.said == ["Eighty percent."]


def test_nothing_happens_without_wake_word(speaker, transcriber):
    frames = split_frames(speech_at_16k(speaker, "What is my battery at?"))
    mic, brain, voice = FakeMic(frames), FakeBrain(), FakeSpeaker()
    assistant = Assistant(mic, WakeWord(), transcriber, brain, voice)
    while mic.frames:
        assistant.step()
    assert brain.heard == []
    assert voice.said == []


def test_wake_word_interrupts_speech(speaker, transcriber):
    mic = FakeMic(split_frames(speech_at_16k(speaker, "Hey Jarvis.")))
    voice = FakeSpeaker(busy_reads=1000)
    assistant = Assistant(mic, WakeWord(), transcriber, FakeBrain(), voice)
    assert assistant.speak("A very long story.") is True
    assert voice.stopped


@pytest.mark.parametrize("peak", [400, 1200, 20000])
def test_transcribes_speech_as_quiet_as_this_mic(speaker, transcriber, peak):
    clean = speech_at_16k(speaker, "Open the calculator.").astype(np.float32)
    quiet = (clean * (peak / np.abs(clean).max())).astype(np.int16)
    assert "calculator" in transcriber.transcribe(quiet).lower()


def test_silence_after_wake_word_gets_a_prompt_then_ends(transcriber):
    voice = FakeSpeaker()
    assistant = Assistant(FakeMic(), WakeWord(), transcriber, FakeBrain(), voice)
    assistant.conversation()
    assert voice.said == ["Yes, sir?"]


class DeafTranscriber:
    def transcribe(self, samples):
        return ""


def loud_frames():
    return [np.full(FRAME_SAMPLES, 2000, dtype=np.int16)] * 10


def test_unclear_speech_after_wake_word_gets_an_apology():
    voice, brain = FakeSpeaker(), FakeBrain()
    assistant = Assistant(FakeMic(loud_frames()), WakeWord(), DeafTranscriber(), brain, voice)
    assistant.conversation()
    assert voice.said == ["Sorry, sir, I didn't catch that."]
    assert brain.heard == []


def test_unclear_noise_in_a_follow_up_ends_quietly(speaker, transcriber):
    class OneGoodAnswer:
        answers = ["What is my battery at?", ""]

        def transcribe(self, samples):
            return self.answers.pop(0)

    silence = [np.zeros(FRAME_SAMPLES, dtype=np.int16)] * 15
    mic = FakeMic(loud_frames() + silence + loud_frames())
    voice = FakeSpeaker()
    Assistant(mic, WakeWord(), OneGoodAnswer(), FakeBrain(), voice).conversation()
    assert voice.said == ["Eighty percent."]


def test_greeting_is_spoken_on_request(transcriber):
    voice = FakeSpeaker()
    assistant = Assistant(FakeMic(), WakeWord(), transcriber, FakeBrain(), voice)
    assistant.request_greeting(returning=True)
    assistant.step()
    assert "Welcome back" in voice.said[0]
