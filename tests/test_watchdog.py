from jarvis import instance
from jarvis.watchdog import FIRST_DELAY_SECONDS, MAX_DELAY_SECONDS, STABLE_SECONDS, next_delay


def test_restarts_quickly_after_running_normally():
    assert next_delay(MAX_DELAY_SECONDS, STABLE_SECONDS + 1) == FIRST_DELAY_SECONDS


def test_slows_down_when_it_keeps_failing_at_once():
    assert next_delay(FIRST_DELAY_SECONDS, 1) == FIRST_DELAY_SECONDS * 2
    assert next_delay(MAX_DELAY_SECONDS, 1) == MAX_DELAY_SECONDS


def test_only_one_instance_can_hold_a_name():
    assert instance.claim("JarvisTestInstance") is True
    assert instance.claim("JarvisTestInstance") is False
