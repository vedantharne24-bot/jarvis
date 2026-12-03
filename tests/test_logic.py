"""Tests that need no microphone, speakers or AI model."""
from types import SimpleNamespace

import numpy as np

from jarvis import brain as brain_module
from jarvis import config, tools
from jarvis.brain import Brain, classify_answer
from jarvis.hearing import FRAME_SAMPLES, NoiseFloor, normalize, pick_language, record_utterance
from jarvis.session import ReturnDetector
from jarvis.tools import Tool, TOOLS, ToolError, _running_process, match_app


def test_classify_answer():
    assert classify_answer("yes please") == "yes"
    assert classify_answer("Go ahead.") == "yes"
    assert classify_answer("haan kar do") == "yes"
    assert classify_answer("no") == "no"
    assert classify_answer("yes, wait, no don't") == "no"
    assert classify_answer("nahi") == "no"
    assert classify_answer("what's the weather") is None
    assert classify_answer("nothing") is None


def test_match_app_prefers_whole_words():
    apps = ["WordPad", "Microsoft Word", "Visual Studio Code", "Uninstall Word", "Google Chrome"]
    assert match_app("word", apps) == "Microsoft Word"
    assert match_app("VS Code", apps) == "Visual Studio Code"
    assert match_app("chrome", apps) == "Google Chrome"
    assert match_app("photoshop", apps) is None
    assert match_app("photoshop", ["Photos"]) is None
    assert match_app("calculater", ["Calculator"]) == "Calculator"


def test_clean_for_speech_drops_leading_title():
    from jarvis.brain import clean_for_speech

    assert clean_for_speech("Sir, the calculator is **open**.") == "The calculator is open."
    assert clean_for_speech("Good evening, sir.") == "Good evening, sir."


def test_open_folder_understands_this_pc(monkeypatch):
    launched = []
    monkeypatch.setattr(tools.subprocess, "Popen", launched.append)
    assert tools.open_folder("This PC") == "Opened This PC."
    assert launched == [["explorer.exe", "shell:MyComputerFolder"]]


def test_protected_processes_cannot_be_closed():
    for name in ("explorer", "lsass", "python", "ollama"):
        try:
            _running_process(name)
        except ToolError as error:
            assert "part of the system" in str(error)
        else:
            raise AssertionError(name)


def fake_response(content="", calls=()):
    tool_calls = [
        SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))
        for name, arguments in calls
    ]
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def chat(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def risky_tool(monkeypatch):
    ran = []
    tool = Tool("risky", "", {}, lambda: ran.append(1) or "Did it.", lambda: "Really?")
    monkeypatch.setitem(brain_module.TOOLS, "risky", tool)
    return ran


def test_risky_tool_waits_for_yes(monkeypatch):
    ran = risky_tool(monkeypatch)
    brain = Brain(FakeClient([fake_response(calls=[("risky", {})])]))
    assert brain.respond("do the risky thing") == "Really?"
    assert ran == []
    assert brain.respond("yes") == "Did it."
    assert ran == [1]


def test_risky_tool_cancelled_by_no(monkeypatch):
    ran = risky_tool(monkeypatch)
    brain = Brain(FakeClient([fake_response(calls=[("risky", {})])]))
    brain.respond("do the risky thing")
    assert "leave it" in brain.respond("no")
    assert ran == []


def test_changing_the_subject_drops_risky_tool(monkeypatch):
    ran = risky_tool(monkeypatch)
    client = FakeClient([fake_response(calls=[("risky", {})]), fake_response("Sunny, sir.")])
    brain = Brain(client)
    brain.respond("do the risky thing")
    assert brain.respond("tell me a joke") == "Sunny, sir."
    assert brain._pending is None
    assert ran == []


def test_safe_tool_result_returns_to_model(monkeypatch):
    ran = []
    tool = Tool("safe", "", {}, lambda: ran.append(1) or "ok")
    monkeypatch.setitem(brain_module.TOOLS, "safe", tool)
    client = FakeClient([fake_response(calls=[("safe", {})]), fake_response("All done.")])
    assert Brain(client).respond("go") == "All done."
    assert ran == [1]
    assert client.requests[1]["messages"][-1]["content"] == "ok"


def test_is_command():
    from jarvis.brain import is_command

    for text in ("Close the calculator.", "Hey Jarvis, open Chrome", "Please, could you mute it?",
                 "calculator band kar do", "chrome khol do"):
        assert is_command(text), text
    for text in ("How do I close a Python file?", "What's my battery at?", "Tell me a joke",
                 "Bhai kya haal hai?"):
        assert not is_command(text), text


def test_command_without_tool_call_is_never_reported_as_done():
    claims = fake_response("The calculator has been closed.")
    brain = Brain(FakeClient([claims, claims]))
    reply = brain.respond("Close the calculator.")
    assert "closed" not in reply
    assert "wasn't able" in reply


def test_command_gets_second_chance_to_call_tool(monkeypatch):
    ran = []
    tool = Tool("safe", "", {}, lambda: ran.append(1) or "ok")
    monkeypatch.setitem(brain_module.TOOLS, "safe", tool)
    client = FakeClient([
        fake_response("Done already."),
        fake_response(calls=[("safe", {})]),
        fake_response("Opened."),
    ])
    assert Brain(client).respond("Open it") == "Opened."
    assert ran == [1]


def test_history_keeps_tool_calls(monkeypatch):
    tool = Tool("safe", "", {}, lambda: "ok")
    monkeypatch.setitem(brain_module.TOOLS, "safe", tool)
    client = FakeClient([fake_response(calls=[("safe", {})]), fake_response("Done."), fake_response("Hi.")])
    brain = Brain(client)
    brain.respond("Open it")
    brain.respond("Hello")
    roles = [m["role"] for m in client.requests[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]


def test_every_dangerous_tool_requires_confirmation():
    assert TOOLS["close_app"].confirm is not None
    assert TOOLS["power"].confirm is not None


def frames(*levels):
    return iter([np.full(FRAME_SAMPLES, level, dtype=np.int16) for level in levels])


def test_record_returns_none_when_nobody_speaks():
    source = frames(*[0] * 200)
    assert record_utterance(lambda: next(source), threshold=300) is None


def test_record_stops_after_a_pause():
    source = frames(*([0] * 3 + [2000] * 10 + [0] * 20))
    samples = record_utterance(lambda: next(source), threshold=300)
    assert samples is not None
    assert samples.max() == 2000
    assert next(source).max() == 0  # It stopped before using all the audio.


def test_record_timeout_can_be_shortened():
    source = frames(*([0] * 30 + [2000] * 10 + [0] * 20))
    assert record_utterance(lambda: next(source), threshold=300, timeout=1.5) is None


def test_your_talking_does_not_raise_the_speech_threshold():
    noise = NoiseFloor()
    for level in [10] * 50 + [1500] * 100:
        noise.add(np.full(FRAME_SAMPLES, level, dtype=np.int16))
    assert noise.speech_threshold == config.MIN_SPEECH_RMS


def test_noisy_room_raises_the_speech_threshold():
    noise = NoiseFloor()
    for _ in range(150):
        noise.add(np.full(FRAME_SAMPLES, 200, dtype=np.int16))
    assert noise.speech_threshold == 500


def test_pick_language_only_chooses_english_or_hindi():
    assert pick_language([("ml", 0.9), ("en", 0.03), ("hi", 0.02)]) == "en"
    assert pick_language([("ml", 0.9), ("hi", 0.08), ("en", 0.02)]) == "hi"
    assert pick_language([("hi", 0.6), ("en", 0.2)]) == "hi"
    assert pick_language([("hi", 0.3), ("en", 0.2)]) == "en"


def test_normalize_boosts_quiet_audio_within_limits():
    quiet = normalize(np.array([0, 1000, -500], dtype=np.int16))
    assert abs(float(np.abs(quiet).max()) - 0.5) < 0.001
    faint = normalize(np.array([0, 10], dtype=np.int16))
    assert float(np.abs(faint).max()) < 0.01  # Room hiss isn't amplified into "speech".
    assert normalize(np.zeros(4, dtype=np.int16)).max() == 0


def test_detector_greets_after_lock():
    detector = ReturnDetector()
    assert detector.update(0, False) is False
    assert detector.update(2, True) is False
    assert detector.update(20, True) is False
    assert detector.update(22, False) is True


def test_detector_ignores_brief_lock():
    detector = ReturnDetector()
    detector.update(0, False)
    detector.update(2, True)
    assert detector.update(4, False) is False


def test_detector_greets_after_sleep_without_lock():
    detector = ReturnDetector()
    detector.update(0, False)
    assert detector.update(3600, False) is True


def test_detector_waits_for_unlock_after_sleep():
    detector = ReturnDetector()
    detector.update(0, False)
    assert detector.update(3600, True) is False
    assert detector.update(3602, False) is True


def test_detector_cooldown():
    detector = ReturnDetector()
    detector.update(0, False)
    assert detector.update(100, False) is True
    detector.update(102, True)
    detector.update(115, True)
    assert detector.update(117, False) is False
    assert config.GREETING_COOLDOWN_SECONDS == 60.0
