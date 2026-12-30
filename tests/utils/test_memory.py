from types import SimpleNamespace
import pytest
import psutil

from elliot.utils import format_bytes, memory_budget, require_memory


@pytest.fixture
def available(monkeypatch):
    """1001 bytes of memory available: a budget of 500."""
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=1001))


class TestMemoryBudget:

    def test_half_available(self, available):
        assert memory_budget() == 500

    @pytest.mark.parametrize("needed", [0, 500])
    def test_require_within_budget(self, available, needed):
        assert require_memory(needed, "A matrix") == 500

    @pytest.mark.parametrize("num_bytes, expected", [
        (500, "500 B"), (1536, "1.5 KiB"), (12 * 2 ** 20, "12.0 MiB"), (3 * 2 ** 29, "1.5 GiB")
    ])
    def test_format_bytes(self, num_bytes, expected):
        assert format_bytes(num_bytes) == expected


class TestMemoryBudgetFailures:

    def test_require_over_budget(self, available):
        with pytest.raises(MemoryError, match="^A matrix needs about 501 B, over the memory budget of 500 B: keep less"):
            require_memory(501, "A matrix", hint="keep less")
