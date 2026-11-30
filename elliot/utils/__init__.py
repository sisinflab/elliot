"""
Module description:

"""


import gc
from contextlib import contextmanager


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
