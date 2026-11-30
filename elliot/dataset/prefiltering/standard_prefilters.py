from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from elliot.namespace import PreFilteringConfig
from elliot.utils.enums import PreFilteringStrategy
from elliot.utils import logging as elog


class PreFilter:
    """The PreFilter class applies various pre-filtering strategies to a user-item interaction dataset.

    This class allows filtering interactions based on different strategies, such as global thresholds,
    user/item k-core filtering, user-specific rating averages, and cold user retention.

    Args:
        data (pd.DataFrame): The input dataset, typically containing 'userId', 'itemId', and 'rating' columns.
        prefiltering_config (List[PreFilteringConfig]): A list of configuration objects specifying filtering strategies.

    Supported pre-filtering strategies:

    - `global_threshold`: Remove interactions with ratings below a fixed threshold or global average.
    - `user_average`: Remove interactions with ratings below the user's average rating.
    - `user_k_core`: Retain users with at least `core` interactions.
    - `item_k_core`: Retain items with at least `core` interactions.
    - `iterative_k_core`: Iteratively apply user and item k-core filtering until convergence.
    - `n_rounds_k_core`: Apply k-core filtering for a fixed number of rounds.
    - `cold_users`: Retain only users with interactions less than or equal to a specified threshold.

    To configure the data pre-filtering, include the appropriate
    settings in the configuration file using the pattern shown below.

    .. code:: yaml

      prefiltering:
        - strategy: global_threshold|user_average|user_k_core|item_k_core|iterative_k_core|n_rounds_k_core|cold_users
          threshold: 3|None
          core: 5
          rounds: 2
        - strategy: global_threshold|user_average|user_k_core|item_k_core|iterative_k_core|n_rounds_k_core|cold_users
          threshold: 3|None
          core: 5
          rounds: 2

    Notes:
        Pre-filtering only applies when `data_config.strategy` is DATASET.
    """

    prefiltering_config: List[PreFilteringConfig]

    def __init__(self, data: pd.DataFrame, prefiltering_config: List[PreFilteringConfig]):
        self.logger = elog.get_logger(self.__class__.__name__)

        # Initializing variables
        self.data = data
        self.prefiltering_config = prefiltering_config

        self._mask: Optional[pd.Series] = None

    def filter(self) -> pd.DataFrame:
        """Apply all configured pre-filtering strategies in sequence to the dataset.

        Returns:
            pd.DataFrame: The filtered dataset.
        """
        dataframe = self.data
        for cfg in self.prefiltering_config:
            dataframe = self.single_filter(dataframe, cfg)
        return dataframe

    def single_filter(self, data: pd.DataFrame, cfg: PreFilteringConfig) -> pd.DataFrame:
        """Apply a single pre-filtering strategy to the dataset based on the provided configuration.

        Args:
            data (pd.DataFrame): Input dataset to be filtered.
            cfg (PreFilteringConfig): Object containing the strategy name and any required parameters.

        Returns:
            pd.DataFrame: The filtered dataset.
        """

        filtered_data = None

        match cfg.strategy:
            case PreFilteringStrategy.GLOBAL_TH:
                if cfg.threshold is None:
                    self.filter_ratings_by_global_average(data)
                else:
                    self.filter_ratings_by_threshold(data, cfg.threshold)

            case PreFilteringStrategy.USER_AVG:
                self.filter_ratings_by_user_average(data)

            case PreFilteringStrategy.USER_K_CORE:
                self.filter_user_k_core(data, cfg.core)

            case PreFilteringStrategy.ITEM_K_CORE:
                self.filter_item_k_core(data, cfg.core)

            case PreFilteringStrategy.ITER_K_CORE:
                filtered_data = self.filter_iterative_k_core(data, cfg.core)

            case PreFilteringStrategy.N_ROUNDS_K_CORE:
                filtered_data = self.filter_n_rounds_k_core(data, cfg.core, cfg.rounds)

            case PreFilteringStrategy.COLD_USERS:
                self.filter_retain_cold_users(data, cfg.threshold)

        return self._apply_mask_and_check(cfg, data, filtered_data)

    def filter_ratings_by_global_average(self, data: pd.DataFrame):
        """Filter out ratings below the global average rating across the dataset.

        Args:
            data (pd.DataFrame): The input dataset.
        """
        threshold = data["rating"].mean()
        self._mask = data['rating'] >= threshold
        self.logger.info(
            "Applied global-average prefilter",
            extra={"context": {"threshold": round(threshold, 1), "above": int(self._mask.sum()), "below": int((~self._mask).sum())}}
        )

    def filter_ratings_by_threshold(self, data: pd.DataFrame, threshold: float):
        """Filter out ratings below a fixed threshold.

        Args:
            data (pd.DataFrame): The input dataset.
            threshold (float): The rating threshold.
        """
        self._mask = data['rating'] >= threshold
        self.logger.info(
            "Applied threshold prefilter",
            extra={"context": {
                "threshold": round(threshold, 1),
                "above": int(self._mask.sum()),
                "below": int((~self._mask).sum())}
            }
        )

    def filter_ratings_by_user_average(self, data: pd.DataFrame):
        """Filter out ratings that fall below each user's average rating.

        Args:
            data (pd.DataFrame): The input dataset.
        """
        self._mask = data['rating'] >= data.groupby('userId')['rating'].transform('mean')
        self.logger.info(
            "Applied user-average prefilter",
            extra={"context": {
                "above": int(self._mask.sum()),
                "below": int((~self._mask).sum())}
            }
        )

    def filter_user_k_core(self, data: pd.DataFrame, threshold: int):
        """Retain only users with at least `threshold` interactions.

        Args:
            data (pd.DataFrame): The input dataset.
            threshold (int): The minimum number of interactions required per user.
        """
        codes, n_users = self._factorize(data["userId"])
        keep = self._k_core_round(codes, n_users, np.ones(len(data), dtype=bool), threshold, "user")
        self._mask = pd.Series(keep, index=data.index)

    def filter_item_k_core(self, data: pd.DataFrame, threshold: int):
        """Retain only items with at least `threshold` interactions.

        Args:
            data (pd.DataFrame): The input dataset.
            threshold (int): The minimum number of interactions required per item.
        """
        codes, n_items = self._factorize(data["itemId"])
        keep = self._k_core_round(codes, n_items, np.ones(len(data), dtype=bool), threshold, "item")
        self._mask = pd.Series(keep, index=data.index)

    def filter_iterative_k_core(self, data: pd.DataFrame, threshold: int) -> pd.DataFrame:
        """Apply iterative k-core filtering by alternating between user and item filtering
        until convergence.

        Args:
            data (pd.DataFrame): The input dataset.
            threshold (int): The minimum number of interactions per user and per item.

        Returns:
            pd.DataFrame: The filtered dataset.
        """
        self.logger.info(
            "Starting iterative k-core prefilter",
            extra={"context": {"core": threshold}}
        )
        data = self._k_core_rounds(data, threshold, n_rounds=None)
        self.logger.info(
            "Completed iterative k-core prefilter",
            extra={"context": {"core": threshold, "remaining": int(len(data))}}
        )

        return data

    def filter_n_rounds_k_core(self, data: pd.DataFrame, threshold: int, n_rounds: int) -> pd.DataFrame:
        """Apply a fixed number of user/item k-core filtering rounds.

        Args:
            data (pd.DataFrame): The input dataset.
            threshold (int): The minimum number of interactions required.
            n_rounds (int): The number of iterations to perform.

        Returns:
            pd.DataFrame: The filtered dataset.
        """
        self.logger.info(
            "Starting fixed-round k-core prefilter",
            extra={"context": {"core": threshold, "rounds": n_rounds}}
        )
        data = self._k_core_rounds(data, threshold, n_rounds=n_rounds)
        self.logger.info(
            "Completed fixed-round k-core prefilter",
            extra={"context": {"core": threshold, "rounds": n_rounds, "remaining": int(len(data))}}
        )

        return data

    def filter_retain_cold_users(self, data: pd.DataFrame, threshold: int):
        """Retain only 'cold' users, i.e., users with `threshold` or fewer interactions.

        Args:
            data (pd.DataFrame): The input dataset.
            threshold (int): The maximum number of interactions to be considered a cold user.
        """
        codes, n_users = self._factorize(data["userId"])
        counts = np.bincount(codes[codes >= 0], minlength=n_users)
        is_cold = (counts > 0) & (counts <= threshold)
        keep = (codes >= 0) & is_cold[np.maximum(codes, 0)] if n_users else np.zeros(len(data), dtype=bool)
        self._mask = pd.Series(keep, index=data.index)
        self.logger.info(
            "Applied cold-user retention prefilter",
            extra={"context": {
                "threshold": threshold,
                "transactions_before": int(len(data)),
                "users_before": int(n_users),
                "transactions_after": int(keep.sum()),
                "users_after": int(is_cold.sum())
            }}
        )

    @staticmethod
    def _factorize(column: pd.Series) -> Tuple[np.ndarray, int]:
        """Encode a column into local integer codes, only used to count occurrences
        (missing values are coded -1, and never counted).

        Args:
            column (pd.Series): The column to encode.

        Returns:
            Tuple[np.ndarray, int]: The per-row codes and the number of distinct values.
        """
        codes, uniques = pd.factorize(column)
        return codes, len(uniques)

    def _k_core_round(
        self,
        codes: np.ndarray,
        n_values: int,
        keep: np.ndarray,
        threshold: int,
        entity: str
    ) -> np.ndarray:
        """Keep, among the rows in `keep`, only those whose value (user or item) occurs
        at least `threshold` times among them, logging the round's statistics.

        Args:
            codes (np.ndarray): Per-row local codes of the counted column.
            n_values (int): Number of distinct codes.
            keep (np.ndarray): Boolean mask of the rows still in the dataset.
            threshold (int): The minimum number of interactions required.
            entity (str): "user" or "item", naming the counted column in the logs.

        Returns:
            np.ndarray: The boolean mask of the rows kept after this round.
        """
        valid = keep & (codes >= 0)
        counts = np.bincount(codes[valid], minlength=n_values)
        new_keep = valid & (counts[np.maximum(codes, 0)] >= threshold) if n_values else valid

        self.logger.info(
            f"Applied {entity} k-core prefilter",
            extra={"context": {
                "core": threshold,
                "transactions_before": int(keep.sum()),
                f"{entity}s_before": int((counts > 0).sum()),
                "transactions_after": int(new_keep.sum()),
                f"{entity}s_after": int(((counts > 0) & (counts >= threshold)).sum())
            }}
        )
        return new_keep

    def _k_core_rounds(self, data: pd.DataFrame, threshold: int, n_rounds: Optional[int]) -> pd.DataFrame:
        """Alternate user and item k-core rounds, either `n_rounds` times or, when it is
        None, until a round removes nothing. Rounds only update a row mask over local
        codes, so the data is filtered once, at the end.

        Args:
            data (pd.DataFrame): The input dataset.
            threshold (int): The minimum number of interactions per user and per item.
            n_rounds (int, optional): Number of rounds; None iterates until convergence.

        Returns:
            pd.DataFrame: The filtered dataset.
        """
        users, n_users = self._factorize(data["userId"])
        items, n_items = self._factorize(data["itemId"])
        keep = np.ones(len(data), dtype=bool)

        remaining, prev_remaining, round_idx = len(data), -1, 0
        while (remaining != prev_remaining) if n_rounds is None else (round_idx < n_rounds):
            if n_rounds is not None:
                self.logger.info(
                    "Running k-core prefilter iteration",
                    extra={"context": {"round": round_idx, "core": threshold}}
                )
            prev_remaining = remaining
            keep = self._k_core_round(users, n_users, keep, threshold, "user")
            keep = self._k_core_round(items, n_items, keep, threshold, "item")
            remaining = int(keep.sum())
            round_idx += 1

        return data[keep]

    def _apply_mask_and_check(
        self,
        cfg: PreFilteringConfig,
        data: pd.DataFrame,
        filtered_data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Apply a boolean mask to the data and checks whether the resulting filtered dataset
        is large enough to be considered valid. If not, returns the original data.

        Args:
            cfg (PreFilteringConfig): The object containing the current strategy configuration.
            data (pd.DataFrame): The original dataset to be filtered.
            filtered_data (pd.DataFrame, optional): Pre-filtered data to use instead of applying
                the mask. If None, `self._mask` is applied to `data`.

        Returns:
            pd.DataFrame: The filtered dataset if the ratio of filtered rows is acceptable;
                otherwise, the original unfiltered dataset.
        """
        filtered_data = filtered_data if filtered_data is not None else data[self._mask]
        ratio = len(filtered_data) / len(data)
        if data.empty or ratio < 0.6:
            self.logger.warning(
                f"Pre-filtering with strategy {cfg.strategy.value} ignored: "
                f"dataset is empty or too reduced using threshold {cfg.threshold}."
            )
            return data
        else:
            return filtered_data
