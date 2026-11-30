from typing import Any, Callable, Dict, Optional, Tuple, Union
import copy
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import torch
from torch.utils.data import DataLoader

from elliot.dataset.samplers.base_data import build_dataloader
from elliot.dataset.samplers.base_sampler import SessionSampler
from elliot.utils import logging
from elliot.utils.enums import SessionStrategy
from elliot.utils.registry import sampler_registry


class Sessions:
    """Ordered, per-user/per-session view of the train set, parallel to
    `Interactions` (which is unordered). Supports two strategies for turning
    a user's train history into sequences:

    - FLAT: one sequence per user, the whole train history.
    - SESSION_ONLY: one sequence per (user, session); if the dataframe carries
      no `sessionId` column, every user has exactly one implicit session, so
      this degenerates to FLAT.

    The tape (and the sorted copy of the ratings matrix) are only built on first use,
    i.e. by sequential models' samplers: every other model never pays for them.

    Args:
        dataframe (pd.DataFrame): Train interactions, with at least 'userId', 'itemId',
            and 'timestamp' columns (and, optionally, 'sessionId').
        name (str): Name of this split (always "train").
        mappings (Tuple[Dict[Any, int], Dict[Any, int]]): (user, item) mappings from
            public ids to private indices.
        sparse (Callable[[], csr_matrix]): Callable returning the train ratings matrix
            shared with `Interactions` (so that building it is deferred), deep-copied
            here so sorting its indices never mutates the original.
        row_codes (Tuple[np.ndarray, np.ndarray]): Private (user, item) id of every row
            of `dataframe`, as `Interactions.row_codes`.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        name: str,
        mappings: Tuple[Dict[Any, int], Dict[Any, int]],
        sparse: Callable[[], csr_matrix],
        row_codes: Tuple[np.ndarray, np.ndarray]
    ):
        self.logger = logging.get_logger(self.__class__.__name__)

        # Initializing variables
        self.name = name

        self._u_map, self._i_map = mappings
        self._n_users = len(self._u_map)
        self._n_items = len(self._i_map)

        self._dataframe = dataframe
        self._source_sparse = sparse
        self._row_codes = row_codes
        self._has_sessions = "sessionId" in dataframe.columns
        self._tape_built = False

        # (configuration, sampler) of the last training sampler built
        self._cached_sampler: Optional[Tuple[tuple, SessionSampler]] = None

    def _ensure_tape(self):
        """Build the tape (and the sorted ratings matrix copy) on first use."""
        if self._tape_built:
            return

        self._sparse = copy.deepcopy(self._source_sparse())
        self._sparse.sort_indices()

        self._build_tape(self._dataframe)

        # Only the arrays are needed from now on
        self._dataframe = self._source_sparse = self._row_codes = None
        self._tape_built = True

    def _build_tape(self, dataframe: pd.DataFrame):
        """Flatten `dataframe` into a single item tape, globally sorted by (user,
        session, timestamp), plus the per-user and per-session boundary arrays used to
        slice it into sequences.

        Args:
            dataframe (pd.DataFrame): Train interactions, with at least 'userId',
                'itemId', and 'timestamp' columns (and, optionally, 'sessionId').
        """
        users, items = self._row_codes
        timestamps = dataframe["timestamp"].to_numpy()

        # Stable sort by (user, session, timestamp): timestamp first, then session, then
        # user, each pass stable, so ties keep the dataframe's own row order
        order = np.argsort(timestamps, kind="stable")
        sessions = dataframe["sessionId"].to_numpy() if self._has_sessions else None
        if sessions is not None:
            order = order[np.argsort(sessions[order], kind="stable")]
        order = order[np.argsort(users[order], kind="stable")]

        self._flat_users = users[order]
        self._flat_items = items[order]
        session_col = sessions[order] if sessions is not None else np.zeros(len(order), dtype=np.int64)

        # Per-user boundary offsets into the flat tape (users are contiguous, since
        # the tape is sorted by user first)
        self._user_offsets = np.searchsorted(self._flat_users, np.arange(self._n_users + 1))

        # A new session starts whenever the user or session column changes from the
        # previous tape position (the train tape is never empty: its domain comes
        # from these very rows)
        is_new_session = np.empty(len(order), dtype=bool)
        is_new_session[0] = True
        is_new_session[1:] = (
            (self._flat_users[1:] != self._flat_users[:-1]) |
            (session_col[1:] != session_col[:-1])
        )

        # Cumulative sum of session-start flags gives each tape position its
        # 0-based, globally unique session index
        self._flat_session = np.cumsum(is_new_session) - 1
        self._n_sessions = int(self._flat_session[-1]) + 1

        # Per-session boundary offsets into the flat tape, plus each session's
        # owning user (the user at its first tape position)
        self._session_offsets = np.searchsorted(self._flat_session, np.arange(self._n_sessions + 1))
        self._session_owner = self._flat_users[self._session_offsets[:-1]]

    def get_dataloader(
        self,
        sampler_name: str,
        strategy: SessionStrategy = SessionStrategy.FLAT,
        batch_size: int = 1024,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any
    ) -> DataLoader:
        """Build (or reuse a cached) dataloader over this split's sessions, for the
        given sampler and session strategy.

        Args:
            sampler_name (str): Name of the sampler registered in `sampler_registry`.
            strategy (SessionStrategy): FLAT or SESSION_ONLY. Defaults to FLAT.
            batch_size (int): Batch size for the returned dataloader. Defaults to 1024.
            seed (int): Random seed forwarded to the sampler. Defaults to 42.
            device (Union[str, torch.device], optional): The consuming model's
                device, where the batches are built. Defaults to None, the CPU (a
                model without a torch device).
            **kwargs (Any): Additional keyword arguments forwarded to the sampler.

        Returns:
            DataLoader: The (possibly cached) dataloader for this sampler/strategy pair.
        """
        # Warn if SESSION_ONLY was requested but this split has no session boundaries
        if strategy == SessionStrategy.SESSION_ONLY and not self._has_sessions:
            self.logger.warning(
                "Sampler requested SESSION_ONLY strategy, but this dataset was loaded with the "
                "FLAT session strategy (no session segmentation was performed); "
                "each user's full history will be treated as a single session."
            )

        device = torch.device(device or "cpu")
        config = (sampler_name, strategy, str(device), seed, kwargs)

        # Reuse the last sampler only if built with this exact configuration
        # (e.g. not across hyperparameter trials changing `max_seq_len`)
        if self._cached_sampler is None or self._cached_sampler[0] != config:
            self._ensure_tape()
            sampler = sampler_registry.get(
                name=sampler_name,
                flat_items=self._flat_items,
                flat_users=self._flat_users,
                flat_session=self._flat_session,
                user_offsets=self._user_offsets,
                session_offsets=self._session_offsets,
                sparse=self._sparse,
                users=list(range(self._n_users)),
                items=list(range(self._n_items)),
                n_users=self._n_users,
                n_items=self._n_items,
                strategy=strategy,
                seed=seed,
                **kwargs
            )
            self._cached_sampler = (config, sampler.to(device))

        sampler = self._cached_sampler[1]
        dataloader = build_dataloader(sampler, batch_size=batch_size, seed=seed)

        return dataloader

    @property
    def owner_users(self) -> np.ndarray:
        """Private (train-space) owning-user index per session."""
        self._ensure_tape()
        return self._session_owner

    @property
    def dims(self) -> Tuple[int, int]:
        """Number of (users, items) in this split."""
        return self._n_users, self._n_items

    @property
    def n_sessions(self) -> int:
        """Total number of sessions in this split."""
        self._ensure_tape()
        return self._n_sessions
