"""
Module description:

"""


import gc
import psutil
from contextlib import contextmanager


from elliot.utils.folder import bounded_file_name


def memory_budget() -> int:
    """The bytes a computation may use.

    Returns:
        int: Half of the memory available now.
    """
    return psutil.virtual_memory().available // 2


def format_bytes(num_bytes: int) -> str:
    """Write a memory size in the largest binary unit it reaches, from bytes to GiB.

    Args:
        num_bytes (int): The bytes.

    Returns:
        str: The size, e.g. "1.5 GiB" or "12.0 MiB".
    """
    for exponent, unit in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
        if num_bytes >= 2 ** exponent:
            return f"{num_bytes / 2 ** exponent:.1f} {unit}"
    return f"{num_bytes} B"


def require_memory(needed: int, what: str, hint: str = "") -> int:
    """Check that a computation fits in the memory budget (`memory_budget`).

    Args:
        needed (int): The bytes the computation needs.
        what (str): What needs them, opening the error message.
        hint (str): How to need less, closing the error message. Defaults to "".

    Returns:
        int: The memory budget.

    Raises:
        MemoryError: If `needed` is over the budget.
    """
    budget = memory_budget()
    if needed > budget:
        raise MemoryError(
            f"{what} needs about {format_bytes(needed)}, over the memory budget "
            f"of {format_bytes(budget)}{': ' + hint if hint else ''}."
        )
    return budget


@contextmanager
def paused_gc():
    """Pause Python's cyclic garbage collector within the block.

    Building millions of small containers (e.g. per-row recommendation lists)
    triggers thousands of collections, the older generations traversing every
    live object; reference counting still frees memory meanwhile. The previous
    state is restored on exit.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def model_file_name(model_name: str, prefix: str = "best-weights") -> str:
    """The name, without extension, of the file holding the weights of a model
    (`Writer.write_model`): `<prefix>-<model_name>`, bounded (`bounded_file_name`).

    Args:
        model_name (str): The name of the model.
        prefix (str): What the weights are. Defaults to "best-weights" (the best epoch's).

    Returns:
        str: The file name, without extension.
    """
    return bounded_file_name(f"{prefix}-{model_name}")
