"""
Module description:
This module provides a popularity class based on number of users who have experienced an item (user-item repetitions in
the dataset are counted once)
"""


import math
import operator

import typing as t
from functools import cached_property


class Popularity(object):
    def __init__(self, dataset, pop_ratio=0.8):
        self._data = dataset
        self._pop_items = {}
        self._sorted_pop_items = {}
        self._short_head = []
        self._long_tail = []
        self._pop_ratio = pop_ratio
        _, self._inv_i_map = self._data.get_inverse_mappings()

    def get_pop_items(self):
        if not self._pop_items:
            self._pop_items = {self._inv_i_map[p]: pop for p, pop in
                               enumerate(self._data.train_set.sparse.astype(bool).sum(axis=0).tolist()[0])}
        return self._pop_items

    def get_sorted_pop_items(self):
        if (not self._pop_items) or (not self._sorted_pop_items):
            self.get_pop_items()
            self._sorted_pop_items = dict(sorted(self._pop_items.items(), key=operator.itemgetter(1), reverse=True))
        return self._sorted_pop_items

    def get_short_head(self):
        if not self._short_head:
            self.get_sorted_pop_items()
            # Budget must be in the same unit as `_sorted_pop_items`' values: the
            # number of non-zero entries in the binary interaction matrix, not
            # `transactions` (which counts raw, possibly-duplicated rows).
            short_head_limit = self._data.train_set.sparse.nnz * self._pop_ratio
            self._short_head = []
            for i, pop in self._sorted_pop_items.items():
                self._short_head.append(i)
                short_head_limit -= pop
                if short_head_limit <= 0:
                    break
        return self._short_head

    def get_long_tail(self):
        if not self._long_tail:
            self.get_short_head()
            short_head = set(self._short_head)
            self._long_tail = [i for i in self._sorted_pop_items.keys() if i not in short_head]
        return self._long_tail

    def get_custom_pop_obj(self, pop_ratio=.8):
        return Popularity(self._data, pop_ratio)

    @cached_property
    def long_tail_set(self) -> t.Set[t.Any]:
        """Long-tail items, as a set."""
        return set(self.get_long_tail())

    @cached_property
    def item_novelty_epc(self) -> t.Dict[t.Any, float]:
        """EPC novelty per item: the share of train users who never interacted with it."""
        num_users = len(self._data.train_set.get_dict())
        if not num_users:
            return {}
        return {item: 1.0 - (count / num_users) for item, count in self._item_count.items()}

    @cached_property
    def item_novelty_efd(self) -> t.Dict[t.Any, float]:
        """EFD novelty per item: -log2 of its share of the train interactions."""
        norm = float(sum(self._item_count.values()))
        if not norm:
            return {}
        return {item: -math.log2(count / norm) for item, count in self._item_count.items()}

    @cached_property
    def max_nov_efd(self) -> float:
        """Largest EFD novelty, i.e. that of the least interacted item."""
        return max(self.item_novelty_efd.values(), default=0.0)

    @cached_property
    def _item_count(self) -> t.Dict[t.Any, int]:
        """Number of train users per (public) item."""
        item_count = {}
        for user_hist in self._data.train_set.get_dict().values():
            for item in user_hist.keys():
                item_count[item] = item_count.get(item, 0) + 1
        return item_count
