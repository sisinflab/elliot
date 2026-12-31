import pytest

from elliot.utils.callback import ElliotCallback, CallbackManager


class _RecordingCallback(ElliotCallback):
    """Callback recording, in a list shared with the others, its name and the value of
    every `mock_event`."""

    def __init__(self, name, calls):
        super().__init__()
        self.name, self.calls = name, calls

    def mock_event(self, value=None):
        self.calls.append((self.name, value))


class TestCallbackManager:

    def test_trigger_in_order(self):
        calls = []
        manager = CallbackManager(callbacks=[_RecordingCallback("A", calls), _RecordingCallback("B", calls)])

        manager.trigger("mock_event", value=42)

        # Every callback, in the order given, with the arguments of the event
        assert calls == [("A", 42), ("B", 42)]

    def test_trigger_non_existing_event(self):
        calls = []
        manager = CallbackManager(callbacks=[_RecordingCallback("A", calls)])

        manager.trigger("non_existing_event")

        assert calls == []


if __name__ == '__main__':
    pytest.main()
