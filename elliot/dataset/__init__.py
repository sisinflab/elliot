"""
Module description:

"""


from typing import Any, Dict

import numpy as np
import pandas as pd


def map_ids(values: pd.Series, mapping: Dict[Any, int]) -> np.ndarray:
    """Map public ids to private indices through a single hash-table lookup 
    instead of an element-wise one (which, for string ids, is orders of magnitude slower 
    on millions of rows).

    Args:
        values (pd.Series): Public ids to map.
        mapping (Dict[Any, int]): Public id -> private index.

    Returns:
        np.ndarray: The int64 private index of each value, -1 where it is unmapped.
    """
    keys = pd.Index(list(mapping.keys()))
    targets = np.fromiter(mapping.values(), dtype=np.int64, count=len(mapping))

    codes = keys.get_indexer(values)
    mapped = np.full(len(codes), -1, dtype=np.int64)
    found = codes >= 0
    mapped[found] = targets[codes[found]]
    return mapped


def stable_group_order(groups: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Indices sorting rows by `groups` first, then by `values`, ties kept in row order:
    the same order as a stable `sort_values([group, value])` (NaN values last), but
    on plain arrays (e.g. `pd.factorize` codes for `groups`), avoiding the cost of
    sorting by the original (possibly string) keys.

    Args:
        groups (np.ndarray): Integer group code of each row.
        values (np.ndarray): Value each row is ordered by within its group.

    Returns:
        np.ndarray: The sorting indices.
    """
    order = np.argsort(values, kind="stable")
    return order[np.argsort(groups[order], kind="stable")]


def rank_within_groups(groups: np.ndarray, values: np.ndarray) -> np.ndarray:
    """1-based ascending rank of every row's value within its group, 
    ties ranked in row order.

    Args:
        groups (np.ndarray): Integer group code of each row.
        values (np.ndarray): Value each row is ranked by within its group.

    Returns:
        np.ndarray: The int64 rank of each row.
    """
    n = len(groups)
    rank = np.empty(n, dtype=np.int64)
    if not n:
        return rank

    order = stable_group_order(groups, values)
    sorted_groups = groups[order]

    # Position of each sorted row within its (contiguous) group
    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    is_start[1:] = sorted_groups[1:] != sorted_groups[:-1]
    starts = np.flatnonzero(is_start)
    group_start = np.repeat(starts, np.diff(np.append(starts, n)))

    rank[order] = np.arange(1, n + 1) - group_start
    return rank


# Submodules import the helpers above from the package: keep these imports after them
from .dataset import DataSet
from .interactions import Interactions
from .sessions import Sessions
from .side_info import FoldSideInfo
from .loader_coordinator import DataSetLoader, build_mock_dataset
