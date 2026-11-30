from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.sparse import csr_matrix
from functools import cached_property

from elliot.dataset.samplers.base_data import build_dataloader
from elliot.utils.registry import sampler_registry


class Interactions:
    """Unordered user-item view of one split (train or eval), parallel to `Sessions`
    (which is ordered). Builds the ratings dict/sparse matrix (lazily, once) and
    exposes per-fold sampler dataloaders.

    A duplicate (user, item) pair (the same interaction repeated at different
    timestamps) is collapsed ONLY in `get_dict()`/`get_positive_items()` - a plain
    `dict` can hold just one value per key, so `_build_pairs()` keeps the rating of
    the most recent occurrence by timestamp (or, absent a `timestamp` column, the
    dataframe's own last row for that pair). The dicts themselves are only built on
    first request, from the flat arrays `_build_pairs()` computes. Every other view -
    `transactions`, `sparse_ratings`, `sparse_counts`, `sparse`, `sparse_tensor` - is
    built directly from the raw dataframe and never collapses repeats.

    Args:
        dataframe (pd.DataFrame): Interactions for this split, with at least
            'userId', 'itemId', and 'rating' columns.
        name (str): Name of this split (e.g. "train", "test", "validation").
        mappings (Tuple[Dict[Any, int], Dict[Any, int]]): (user, item) mappings from
            public ids to private indices.
        inv_mappings (Tuple[List[Any], List[Any]]): Inverse (user, item) mappings from
            private indices back to public ids.
        row_codes (Tuple[np.ndarray, np.ndarray]): Private (user, item) id of every row
            of `dataframe`, -1 where cold (absent from `mappings`).
    """

    dataframe: pd.DataFrame
    dims: Tuple[int, int]
    transactions: int
    sparse: csr_matrix
    sparse_ratings: csr_matrix
    sparse_counts: csr_matrix
    sparse_tensor: torch.Tensor

    def __init__(
        self,
        dataframe: pd.DataFrame,
        name: str,
        mappings: Tuple[Dict[Any, int], Dict[Any, int]],
        inv_mappings: Tuple[List[Any], List[Any]],
        row_codes: Tuple[np.ndarray, np.ndarray]
    ):
        # Initializing variables
        self.name = name

        self._dataframe = dataframe

        # Set mappings
        self._u_map, self._i_map = mappings
        self._u_map_inv, self._i_map_inv = inv_mappings

        # (configuration, sampler) of the last training sampler built
        self._cached_sampler = None

        # Private id of every row's user and item, -1 where cold (absent from this
        # fold's mappings): shared by every view built below
        self._row_users, self._row_items = (np.asarray(c, dtype=np.int64) for c in row_codes)

        # The ratings dict's content, as flat arrays: the dicts themselves (`get_dict()`)
        # are only materialized on first request
        self._build_pairs()

        self._users = [self._u_map_inv[u] for u in self._pair_owners.tolist()]
        self._items = sorted(self._i_map_inv[i] for i in np.unique(self._pair_items).tolist())
        self._n_users = len(self._users)
        self._n_items = len(self._items)

    def _build_pairs(self):
        """Compute the content of the ratings dict (`user -> {item: rating}`) as flat
        arrays, in the very order the dict holds it:

        - `_pair_owners`: the (private) users holding an entry, in order of first
          appearance by timestamp; a non-cold user whose items are all cold still holds
          an (empty) entry;
        - `_pair_items`/`_pair_ratings`: every distinct non-cold (user, item) pair,
          grouped by user (in `_pair_owners` order) and, within a user, in order of
          first appearance by timestamp, holding the rating of its most recent
          occurrence (ties broken by the dataframe's own row order, as is the order
          itself without a `timestamp` column);
        - `_pair_bounds`: the offsets of each user's pairs (`_pair_owners[k]` owns
          `_pair_items[_pair_bounds[k]:_pair_bounds[k + 1]]`);
        - `_transactions`: the number of non-cold rows, repeats counted individually.
        """
        users, items = self._row_users, self._row_items
        ratings = self._dataframe["rating"].to_numpy()

        if "timestamp" in self._dataframe.columns:
            # Stable: same-timestamp rows keep the dataframe's own row order
            order = np.argsort(self._dataframe["timestamp"].to_numpy(), kind="stable")
            users, items, ratings = users[order], items[order], ratings[order]

        # Every non-cold user holds an entry, even if all of its items are cold
        # (`pd.unique` keeps the order of first appearance)
        warm = users >= 0
        users, items, ratings = users[warm], items[warm], ratings[warm]
        owners = pd.unique(users)

        known = items >= 0
        users, items, ratings = users[known], items[known], ratings[known]
        self._transactions = int(len(users))

        n = len(users)
        if n:
            # Collapse repeated pairs: `pd.factorize` numbers distinct pairs in order of
            # first appearance (their place in the dict), so a row is a pair's first
            # occurrence exactly when its code exceeds every previous one
            key = users * len(self._i_map) + items
            codes, _ = pd.factorize(key)
            is_first = np.empty(n, dtype=bool)
            is_first[0] = True
            is_first[1:] = codes[1:] > np.maximum.accumulate(codes[:-1])
            first_pos = np.flatnonzero(is_first)

            # Each pair ends with the rating of its last occurrence
            last_pos = np.zeros(len(first_pos), dtype=np.int64)
            np.maximum.at(last_pos, codes, np.arange(n, dtype=np.int64))

            pair_users, pair_items, pair_ratings = users[first_pos], items[first_pos], ratings[last_pos]

            # Group pairs by owner (in entry order); pairs are already in first-appearance
            # order, which a stable sort keeps within each owner
            owner_rank = np.full(len(self._u_map), -1, dtype=np.int64)
            owner_rank[owners] = np.arange(len(owners))
            pair_rank = owner_rank[pair_users]
            order = np.argsort(pair_rank, kind="stable")
            pair_items, pair_ratings, pair_rank = pair_items[order], pair_ratings[order], pair_rank[order]
        else:
            pair_items = np.empty(0, dtype=np.int64)
            pair_ratings = ratings[:0]
            pair_rank = np.empty(0, dtype=np.int64)

        self._pair_owners = owners
        self._pair_items = pair_items
        self._pair_ratings = pair_ratings
        self._pair_bounds = np.searchsorted(pair_rank, np.arange(len(owners) + 1))

    @cached_property
    def _p_dict(self) -> Dict[int, Dict[int, Any]]:
        """The ratings dict, keyed by private ids, built from the pair arrays."""
        items, ratings = self._pair_items.tolist(), self._pair_ratings.tolist()
        bounds = self._pair_bounds.tolist()
        return {
            user: dict(zip(items[bounds[k]:bounds[k + 1]], ratings[bounds[k]:bounds[k + 1]]))
            for k, user in enumerate(self._pair_owners.tolist())
        }

    @cached_property
    def _dict(self) -> Dict[Any, Dict[Any, Any]]:
        """The ratings dict, keyed by public ids, translated from `_p_dict`."""
        u_inv, i_inv = self._u_map_inv, self._i_map_inv
        return {
            u_inv[user]: {i_inv[i]: v for i, v in inner.items()}
            for user, inner in self._p_dict.items()
        }

    @property
    def row_codes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Private (user, item) id of every row of the dataframe, -1 where cold."""
        return self._row_users, self._row_items

    def get_dataloader(
        self,
        sampler_name: str,
        batch_size: int = 1024,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any
    ) -> DataLoader:
        """Build (or reuse a cached) dataloader over this split's interactions, for
        the given sampler.

        Args:
            sampler_name (str): Name of the sampler registered in `sampler_registry`.
            batch_size (int): Batch size for the returned dataloader. Defaults to 1024.
            seed (int): Random seed forwarded to the sampler. Defaults to 42.
            device (Union[str, torch.device], optional): The consuming model's
                device, where the batches are built. Defaults to None, the CPU (a
                model without a torch device).
            **kwargs (Any): Additional keyword arguments forwarded to the sampler.
                An explicit `transactions` overrides the sampler's event count and,
                combined with a cache-size mismatch, forces a rebuild.

        Returns:
            DataLoader: The (possibly cached) dataloader for this sampler.
        """
        # Default event budget: one event per distinct (user, item) pair
        transactions = kwargs.pop("transactions", None)
        if transactions is None:
            transactions = self.get_unique_pairs()

        device = torch.device(device or "cpu")
        config = (sampler_name, str(device), seed, transactions, kwargs)

        # Reuse the last sampler only if built with this exact configuration
        # (e.g. not across hyperparameter trials changing `neg_samples`)
        if self._cached_sampler is None or self._cached_sampler[0] != config:
            # Private users in the ratings dict's key order, sorted distinct private items
            sampler = sampler_registry.get(
                name=sampler_name,
                train_dict=self.get_dict(private=True),
                transactions=transactions,
                users=self._pair_owners.tolist(),
                items=np.unique(self._pair_items).tolist(),
                n_users=self._n_users,
                n_items=self._n_items,
                seed=seed,
                **kwargs
            )
            self._cached_sampler = (config, sampler.to(device))

        sampler = self._cached_sampler[1]
        dataloader = build_dataloader(sampler, batch_size=batch_size, seed=seed)

        return dataloader

    def build_items_neighbour(self) -> Dict[int, List[int]]:
        """Build, for every item, the list of user (private) indices that
        interacted with it, derived from `self.sparse`.

        Returns:
            Dict[int, List[int]]: Mapping from private item index to the list of
                private user indices that interacted with it.
        """
        # (row, col) = (user, item) index pairs for every non-zero entry
        row, col = self.sparse.nonzero()
        edge_index = np.array([row, col])

        # For each item, find its edges (columns matching that item) and collect
        # the owning users (row) on the other end
        iu_dict = {
            i: edge_index[0, iu].tolist()
            for i, iu in enumerate(list((edge_index[1] == i).nonzero()[0] for i in self._items))
        }

        return iu_dict

    @cached_property
    def sparse_ratings(self) -> csr_matrix:
        """Sparse (users x items) matrix of raw ratings, built directly from the
        DataFrame: a duplicate (user, item) pair is never collapsed - repeated rows
        simply sum into the same cell (scipy's own COO->CSR construction)."""
        return self._rows_to_sparse(self._dataframe["rating"].to_numpy(dtype=np.float64))

    @cached_property
    def sparse_counts(self) -> csr_matrix:
        """Sparse (users x items) matrix of per-pair interaction repetition counts
        (>=1 for every seen pair; >1 wherever a user repeated the same interaction).
        Suitable as an implicit-feedback confidence signal."""
        return self._rows_to_sparse(np.ones(len(self._dataframe), dtype=np.float64))

    @cached_property
    def sparse(self) -> csr_matrix:
        """Sparse (users x items) binary interaction matrix."""
        return self.sparse_ratings.astype(bool).astype('float32')

    @cached_property
    def sparse_tensor(self) -> torch.Tensor:
        """Sparse (users x items) COO `torch.Tensor` view of `self.sparse`."""
        coo = self.sparse.tocoo()
        indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
        values = torch.tensor(coo.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, size=coo.shape).coalesce()

    @property
    def dataframe(self) -> pd.DataFrame:
        """The raw interactions DataFrame for this split."""
        return self._dataframe

    @property
    def dims(self) -> Tuple[int, int]:
        """Number of (users, items) in this split."""
        return self._n_users, self._n_items

    @property
    def transactions(self) -> int:
        """Total number of (non-cold) raw interaction rows in this split, duplicate
        (user, item) pairs counted individually."""
        return self._transactions

    def get_users_items(self) -> Tuple[List[Any], List[Any]]:
        """Return the public users and items appearing in this split.

        Returns:
            Tuple[List[Any], List[Any]]: The (users, items) found in the dict.
        """
        return self._users, self._items

    def get_dict(self, private: bool = False) -> Dict[Any, Dict[Any, float]]:
        """Return the ratings dict for this split.

        Args:
            private (bool): If True, return the private-id-keyed dict; otherwise the
                public-id-keyed one. Defaults to False.

        Returns:
            Dict[Any, Dict[Any, float]]: The ratings dict.
        """
        return self._dict if not private else self._p_dict

    def get_unique_pairs(self) -> int:
        """Number of distinct (user, item) pairs in this split's ratings dict.

        Returns:
            int: The number of distinct (user, item) pairs.
        """
        return int(len(self._pair_items))

    def get_positive_items(self) -> List[List[int]]:
        """Return the list of positive (private) item indices for every mapped
        (private) user index, sorted by user index. Users with no interactions in
        this split get an empty list, so the result is always aligned with the
        fold's user domain.

        Returns:
            List[List[int]]: Positive item indices per user.
        """
        items = self._pair_items.tolist()
        starts = self._pair_bounds[:-1].tolist()
        sizes = np.diff(self._pair_bounds).tolist()

        # Each owner's list, built as a set of the user's dict keys would be, 
        # then materialized as a plain list; a single item needs no set, its list is the item alone
        per_owner = [
            [items[s]] if c == 1 else list(set(dict.fromkeys(items[s:s + c]))) if c else []
            for s, c in zip(starts, sizes)
        ]

        # Lay them out by private user index, users without an entry getting a fresh []
        owner_slot = np.full(len(self._u_map), -1, dtype=np.int64)
        owner_slot[self._pair_owners] = np.arange(len(self._pair_owners))
        return [per_owner[k] if k >= 0 else [] for k in owner_slot.tolist()]

    def _rows_to_sparse(self, values: np.ndarray) -> csr_matrix:
        """Build a sparse (users x items) matrix directly from this split's raw
        DataFrame, one contribution per interaction row (cold rows excluded).
        Duplicate (user, item) rows are never collapsed to a single entry.

        Args:
            values (np.ndarray): Per-row values to place at each (user, item)
                coordinate (e.g. the ratings, or all ones for occurrence counts),
                aligned positionally with `self._dataframe`.

        Returns:
            csr_matrix: The sparse matrix, shaped `(len(u_map), len(i_map))`.
        """
        users, items = self._row_users, self._row_items
        # Ids absent from the mappings map to -1: exactly the cold rows
        not_cold = (users >= 0) & (items >= 0)

        return csr_matrix(
            (values[not_cold], (users[not_cold], items[not_cold])),
            dtype=float, shape=(len(self._u_map), len(self._i_map))
        )
