from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
from functools import partial
import numpy as np
import pandas as pd
import logging as pylog

from elliot.dataset.modular_loaders import SideInformation
from elliot.dataset.interactions import Interactions
from elliot.dataset.sessions import Sessions
from elliot.dataset.side_info import FoldSideInfo
from elliot.namespace import ExperimentConfig
from elliot.utils import logging

if TYPE_CHECKING:
    from elliot.evaluation.protocol import EvalProtocol


class DataSet:
    """Train/eval pair for one fold. Wraps the fold's `Interactions` (train and eval)
    and `Sessions` (train) views, plus its private view of the side information
    (`FoldSideInfo`), all sharing the fold's (user, item) mappings. How the
    eval view is evaluated is up to the fold's `EvalProtocol`, attached from outside
    as `protocol` by `elliot.evaluation.protocol.prepare_protocols()`: the dataset
    only hosts it, so that it lives (and is shared) exactly as long as the fold.

    Args:
        config (ExperimentConfig): Experiment configuration object.
        train_data (pd.DataFrame): Train interactions.
        eval_data (pd.DataFrame): Eval (test/validation) interactions.
        side_info (SideInformation, optional): Shared, centrally-cached side-information handle.
            Defaults to None.
        evaluation_set (str): Name of this fold's eval split ("test" or "validation").
            Defaults to "test".
        fold_index (Tuple[int, Optional[int]]): Tuple containing the complete fold index.
            Defaults to `(0, None)`.
    """

    train_set: Interactions
    eval_set: Interactions
    train_sessions: Sessions
    side_info: Optional[FoldSideInfo] = None

    def __init__(
        self,
        config: ExperimentConfig,
        train_data: pd.DataFrame,
        eval_data: pd.DataFrame,
        side_info: Optional[SideInformation] = None,
        evaluation_set: str = "test",
        fold_index: Tuple[int, Optional[int]] = (0, None),
        *args,
        **kwargs
    ):
        self.logger = logging.get_logger(
            self.__class__.__name__, pylog.CRITICAL if config.config_test else pylog.DEBUG
        )

        # Initializing variables
        self.config = config
        self.args = args
        self.kwargs = kwargs

        self._users: List[Any] = []
        self._items: List[Any] = []
        self._p_users: List[Any] = []
        self._p_items: List[Any]  = []
        self._u_map: Dict[Any, int] = {}
        self._i_map: Dict[Any, int] = {}
        self._evaluation_set = evaluation_set
        self._protocol: Optional["EvalProtocol"] = None

        self.fold_index = fold_index

        # Discover this fold's (user, item) domain from the raw train DataFrame: the
        # sorted distinct ids, whose positions are the private ids, along with the
        # private id of every train row (both from a single pass over each column)
        user_index, train_users = self._discover_domain(train_data["userId"])
        item_index, train_items = self._discover_domain(train_data["itemId"])
        self._users = user_index.tolist()
        self._items = item_index.tolist()

        # Assign each public user/item id a private, 0-based index
        self._p_users = list(range(len(self._users)))
        self._p_items = list(range(len(self._items)))

        self._u_map = dict(zip(self._users, self._p_users))
        self._i_map = dict(zip(self._items, self._p_items))

        # Build the train view from raw data
        self.train_set = Interactions(
            dataframe=train_data,
            name="train",
            mappings=self.get_mappings(),
            inv_mappings=self.get_inverse_mappings(),
            row_codes=(train_users, train_items)
        )

        num_users, num_items = self.train_set.dims
        transactions = self.train_set.transactions
        sparsity = 1 - (transactions / (num_users * num_items))

        self.logger.info(
            f"Statistics\t"
            f"Users:\t{num_users}\t"
            f"Items:\t{num_items}\t"
            f"Transactions:\t{transactions}\t"
            f"Sparsity:\t{sparsity}"
        )

        # Build the eval view, sharing this fold's (user, item) mappings with train
        # (eval ids absent from the train domain, i.e. cold, get -1)
        self.eval_set = Interactions(
            dataframe=eval_data,
            name=self._evaluation_set,
            mappings=self.get_mappings(),
            inv_mappings=self.get_inverse_mappings(),
            row_codes=(
                user_index.get_indexer(eval_data["userId"]),
                item_index.get_indexer(eval_data["itemId"])
            )
        )

        if side_info is not None:
            # Log each loader's user/item coverage against this fold's train domain
            for name, loader in side_info.items():
                mapped_users, mapped_items = loader.get_mapped()
                missing_users = len(set(self._u_map.keys()) - set(mapped_users))
                missing_items = len(set(self._i_map.keys()) - set(mapped_items))
                self.logger.info(
                    "Side information aligned",
                    extra={
                        "context": {
                            "source": name,
                            "users_in_side": len(mapped_users),
                            "items_in_side": len(mapped_items),
                            "missing_users_vs_train": missing_users,
                            "missing_items_vs_train": missing_items,
                            "alignment_mode": loader.alignment,
                            "materialization": loader.materialization,
                        }
                    },
                )

            # Build the fold's private view of the (shared) side information
            self.side_info = FoldSideInfo(
                side_info=side_info,
                mappings=self.get_mappings(),
                inv_mappings=self.get_inverse_mappings()
            )

        # Build the ordered, per-user/session view of train for sequential models
        train_set = self.train_set
        self.train_sessions = Sessions(
            dataframe=train_set.dataframe,
            name="train",
            mappings=self.get_mappings(),
            sparse=partial(getattr, train_set, "sparse_ratings"),
            row_codes=train_set.row_codes
        )

    @staticmethod
    def _discover_domain(column: pd.Series) -> Tuple[pd.Index, np.ndarray]:
        """Collect a column's distinct ids, sorted, together with the position of every
        row's id in it (its private id), from a single factorization of the column
        (which never holds missing values: `DataSetLoader` drops them on load).

        Args:
            column (pd.Series): The train `userId` or `itemId` column.

        Returns:
            Tuple[pd.Index, np.ndarray]: The sorted distinct ids, and the int64
                private id of every row.
        """
        codes, uniques = pd.factorize(column, sort=True)
        return pd.Index(uniques), codes.astype(np.int64, copy=False)

    @property
    def evaluation_set(self) -> str:
        """Name of this fold's eval split ("test" or "validation")."""
        return self._evaluation_set

    @property
    def protocol(self) -> "EvalProtocol":
        """This fold's evaluation protocol.

        Raises:
            RuntimeError: If no protocol has been attached to this dataset yet.
        """
        if self._protocol is None:
            raise RuntimeError("This DataSet has no evaluation protocol: call "
                               "`elliot.evaluation.protocol.prepare_protocols()` first.")
        return self._protocol

    @protocol.setter
    def protocol(self, protocol: "EvalProtocol"):
        self._protocol = protocol

    def get_mappings(self) -> Tuple[Dict[Any, int], Dict[Any, int]]:
        """Return this fold's (user, item) public-to-private id mappings.

        Returns:
            Tuple[Dict[Any, int], Dict[Any, int]]: The (user, item) mappings.
        """
        return self._u_map, self._i_map

    def get_inverse_mappings(self) -> Tuple[List[Any], List[Any]]:
        """Return this fold's (user, item) private-to-public id mappings, as lists
        indexed by private id.

        Returns:
            Tuple[List[Any], List[Any]]: The (user, item) inverse mappings.
        """
        return self._users, self._items

    def get_users_items(self, private: bool = False) -> Tuple[List[Any], List[Any]]:
        """Return this fold's (user, item) domain.

        Args:
            private (bool): If True, return private (index-space) ids; otherwise
                public ids. Defaults to False.

        Returns:
            Tuple[List[Any], List[Any]]: The (users, items) in this fold's domain.
        """
        return (self._users, self._items) if not private else (self._p_users, self._p_items)
