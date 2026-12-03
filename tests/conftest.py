import pytest

from jarvis import memory


@pytest.fixture(autouse=True)
def temporary_memory(monkeypatch):
    """Tests must never touch your real memory, conversations or reminders."""
    store = memory.Store(":memory:")
    monkeypatch.setattr(memory, "_store", store)
    return store
