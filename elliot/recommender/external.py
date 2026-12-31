"""
Recommendations computed elsewhere, scored on the eval rows of a fold as models are
"""

from typing import Any, List, Optional
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from elliot.dataset import DataSet
from elliot.namespace import ExternalRecsConfig, InteractionsReaderConfig, as_config
from elliot.utils import logging
from elliot.utils.folder import file_name
from elliot.utils.read import Reader



class RecommendationFile:
    """The recommendations of a file, as the scores of the users and items of a fold:
    `predict` gives them as a model would, so that `collect` ranks them on the fold's
    eval rows exactly as it ranks a model's (seen items masked, sampled candidates,
    top-k). It is not a recommender: nothing is trained, and the items a user was not
    recommended score -inf, so they are never ranked.

    Rows whose user or item is not among the fold's training ones are dropped, as are
    rows without a valid score; a user-item pair listed more than once keeps its best
    score. Without a score column, the order of the file ranks the items of a user.

    Args:
        path (str): The file: one row per (user, item, score).
        dataset (DataSet): The fold the recommendations are scored on.
        name (str): The name of the recommendations.
        id_space (str): "public" (the dataset's ids) or "private" (Elliot's indices of
            the fold's training users and items). Defaults to "public".
        reader_config (InteractionsReaderConfig, optional): How to read the file (separator,
            header, columns: the score is the rating column). Defaults to a headerless,
            tab-separated file with the user, the item and the score.
    """

    def __init__(
        self,
        path: str,
        dataset: DataSet,
        name: str,
        id_space: str = "public",
        reader_config: Optional[InteractionsReaderConfig] = None
    ):
        if id_space not in ("public", "private"):
            raise ValueError(f"Unknown id space {id_space!r}: either 'public' or 'private'.")
        self.logger = logging.get_logger(self.__class__.__name__)
        self.reader = Reader()
        self.name = name
        self.path = path
        self.id_space = id_space

        reader_config = reader_config or InteractionsReaderConfig()
        num_users, num_items = dataset.train_set.dims
        users, items, scores = self._read(path, dataset, id_space, reader_config)

        # Scores, and which of them are recommendations (a stored score may be 0)
        shape = (num_users, num_items)
        self._scores = sp.csr_matrix((scores, (users, items)), shape=shape, dtype=np.float32)
        self._listed = sp.csr_matrix((np.ones(len(users), dtype=bool), (users, items)), shape=shape)

        self.logger.info(
            "Recommendations loaded",
            extra={"context": {"name": name, "users": int(np.unique(users).size), "rows": len(users)}}
        )

    @classmethod
    def from_config(cls, external_recs_config, dataset: DataSet) -> List["RecommendationFile"]:
        """The recommendations of an `external_recs` external_recs_config on a fold: its file (`path`,
        named `name` or after the file), or every file of its folder (`folder`,
        filtered by `reader.patterns` and `reader.ext`, sorted), named after its file.

        Args:
            external_recs_config (ExternalRecsConfig | dict): The external_recs_config.
            dataset (DataSet): The fold the recommendations are scored on.

        Returns:
            List[RecommendationFile]: The recommendations of every file.

        Raises:
            FileNotFoundError: If a folder holds no recommendation file.
        """
        external_recs_config = as_config(ExternalRecsConfig, external_recs_config)
        if external_recs_config.path is not None:
            files = [(external_recs_config.name or file_name(external_recs_config.path), external_recs_config.path)]
        else:
            paths = sorted(
                Reader().read_folder(external_recs_config.folder, patterns=external_recs_config.reader.patterns, ext=external_recs_config.reader.ext)
            )
            if not paths:
                raise FileNotFoundError(f"No recommendation file in folder '{external_recs_config.folder}'.")
            files = [(file_name(path), path) for path in paths]
        return [
            cls(path, dataset, name, id_space=external_recs_config.id_space, reader_config=external_recs_config.reader) 
            for name, path in files
        ]

    def _read(self, path: str, dataset: DataSet, id_space: str, reader: InteractionsReaderConfig):
        """Read the file into private (user, item, score) arrays, one per user-item pair."""
        user_col, item_col, score_col, _ = reader.column_names()
        data = self.reader.read_tabular(
            path=path,
            header=reader.header,
            columns=[user_col, item_col, score_col],
            # Scores as text, converted below: an invalid one drops its row, not the file
            datatypes={user_col: "string", item_col: "string", score_col: "string"},
            sep=reader.sep,
            encoding=reader.encoding
        )
        if data.empty:
            raise ValueError(f"No recommendations in '{path}'.")

        # The requested columns, named as requested (in order, without a header)
        missing = [c for c in (user_col, item_col) if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns {missing} in '{path}'.")
        data = data.rename(columns={user_col: "userId", item_col: "itemId", score_col: "score"})

        if "score" in data.columns:
            score = pd.to_numeric(data["score"], errors="coerce")
        else:
            # The order of the file ranks the items of each user
            score = -data.groupby("userId", sort=False).cumcount().astype(float)

        users = self._map(
            data["userId"], dataset.get_mappings()[0], id_space, len(dataset.get_inverse_mappings()[0])
        )
        items = self._map(
            data["itemId"], dataset.get_mappings()[1], id_space, len(dataset.get_inverse_mappings()[1])
        )

        valid = (users >= 0) & (items >= 0) & np.isfinite(score.to_numpy(dtype=float))
        if not valid.all():
            self.logger.warning(
                "Dropped recommendations of users or items not in the fold's training set, "
                "or without a valid score",
                extra={"context": {"name": self.name, "rows": int((~valid).sum())}}
            )

        frame = pd.DataFrame(
            {"u": users[valid], "i": items[valid], "s": score.to_numpy(dtype=float)[valid]}
        )
        # A pair listed more than once keeps its best score
        frame = frame.sort_values("s", ascending=False, kind="mergesort").drop_duplicates(["u", "i"])
        return frame["u"].to_numpy(), frame["i"].to_numpy(), frame["s"].to_numpy(dtype=np.float32)

    @staticmethod
    def _map(ids: pd.Series, mapping: dict, id_space: str, size: int) -> np.ndarray:
        """Private indices of `ids` (-1 for those not in the fold's training set)."""
        if id_space == "private":
            indices = pd.to_numeric(ids, errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(indices) & (indices >= 0) & (indices < size) & (indices == np.floor(indices))
            return np.where(valid, np.nan_to_num(indices), -1).astype(np.int64)
        return ids.astype(str).str.strip().map(mapping).fillna(-1).to_numpy(dtype=np.int64)

    def predict(self, user_indices: torch.Tensor, item_indices: Optional[torch.Tensor] = None, **kwargs: Any) -> torch.Tensor:
        """The scores of users for every item, or for their candidates `item_indices`
        (padded with -1): -inf for the items not recommended to them.

        Args:
            user_indices (torch.Tensor): Private user indices.
            item_indices (torch.Tensor, optional): Private candidate items per user.

        Returns:
            torch.Tensor: The scores, (users x items) or (users x candidates).
        """
        rows = user_indices.cpu().numpy()
        scores = torch.from_numpy(self._scores[rows].toarray())
        listed = torch.from_numpy(self._listed[rows].toarray())
        scores[~listed] = -torch.inf

        if item_indices is None:
            return scores

        candidates = item_indices.cpu()
        picked = scores.gather(1, candidates.clamp(min=0))
        picked[candidates < 0] = -torch.inf
        return picked
