from typing import Callable, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
import math

from elliot.namespace import SplittingConfig, SplittingSingleConfig, as_config, check_range
from elliot.dataset import rank_within_groups, stable_group_order
from elliot.utils.enums import SplittingStrategy
from elliot.utils.write import Writer
from elliot.utils import logging


class Splitter:
    """The Splitter class is responsible for performing various dataset splitting strategies,
    such as Train/Test, Train/Validation/Test, K-Folds, temporal splits, and random subsampling.
    It supports both in-memory splits and optionally saving the results to disk.

    This class is designed to work with user-item interaction data in a recommender systems context,
    where splitting must often respect user-level chronology.

    It receives only what it uses, so it can be built without an experiment: it splits
    the data a `DataSetLoader` loaded (`loader.dataframe`), and `loader.build(splits)`
    turns its splits into the folds.

    Args:
        data (pd.DataFrame): The dataset to be split, typically containing at least
            'userId' and 'timestamp' columns.
        splitting_config (SplittingConfig | dict): The splitting strategies.
        seed (int): Random seed, for reproducibility; default is 42.
        has_real_timestamps (bool): Whether 'timestamp' holds real, cross-user-comparable
            timestamps rather than a synthetic per-user order key (e.g. for sequence data
            loaded without real timestamps: `DataSetLoader.has_real_timestamps`).
            Defaults to True.

    Supported splitting strategies:

    - `fixed_timestamp`: Splits data using a predefined, ratio-based or computed timestamp threshold.
    - `best_timestamp`: Automatically selects the best timestamp across users for splitting.
    - `temporal_hold_out`: Uses the most recent interactions (per user) for testing.
    - `temporal_leave_n_out`: Leaves the last N events per user as the test set.
    - `random_subsampling`: Randomly subsamples training and testing data across folds.
    - `random_cross_validation (K-Folds)`: Performs stratified K-Fold cross-validation.

    To configure the data splitting, include the appropriate
    settings in the configuration file using the pattern shown below.

    .. code:: yaml

      splitting:
        save_on_disk: True|False
        save_folder: path/to/folder
        sequential: True|False
        test_splitting:
          strategy: fixed_timestamp|temporal_hold_out|random_subsampling|random_cross_validation
          timestamp: 1609786061
          test_ratio: 0.2
          leave_n_out: 1
          folds: 5
        validation_splitting:
          strategy: fixed_timestamp|temporal_hold_out|random_subsampling|random_cross_validation
          timestamp: 1609786061
          test_ratio: 0.2
          leave_n_out: 1
          folds: 5

    Notes:
        Splitting is required and will be applied only if `data_config.strategy` is set to 'dataset'.
        When `data` carries a `sessionId` column, every splitting strategy operates at session
        granularity: a whole session is always assigned to the same side of a split, never divided
        between train and test (or train and validation): users with a single session can never
        be split (a `DataSetLoader` drops them).
    """

    splitting_config: SplittingConfig

    def __init__(
        self,
        data: pd.DataFrame,
        splitting_config: Union[SplittingConfig, dict],
        seed: int = 42,
        has_real_timestamps: bool = True
    ):
        self.logger = logging.get_logger(self.__class__.__name__, seed=seed)
        self.writer = Writer()

        # Initializing variables
        self.data = data
        self.splitting_config = as_config(SplittingConfig, splitting_config)
        self.has_real_timestamps = has_real_timestamps

        # Per-`handle_hierarchy` state: (data being split, its cached user
        # factorizations), and the test masks produced while splitting it
        self._factorized: Optional[Tuple[pd.DataFrame, dict]] = None
        self._split_masks: list = []

        np.random.seed(seed)

    def process_splitting(
        self
    ) -> List[Tuple[List[Tuple[pd.DataFrame, pd.DataFrame]], pd.DataFrame, pd.DataFrame]]:
        """Execute the configured splitting strategy (Train/Test or Train/Validation/Test).

        Returns:
            List[Tuple[List[Tuple[pd.DataFrame, pd.DataFrame]], pd.DataFrame, pd.DataFrame]]:
                A list of ([(train, val), ...], train, test) tuples.
        """

        tuple_list = self.handle_hierarchy(self.data, self.splitting_config.test_splitting)

        if self.splitting_config.validation_splitting is not None:
            tuple_list = [
                (
                    self.handle_hierarchy(train, self.splitting_config.validation_splitting),
                    train,
                    test
                ) for train, test in tuple_list
            ]
            self.logger.info(
                "Completed data split",
                extra={"context": {"strategy": "train_val_test", "folds": len(tuple_list)}}
            )
        else:
            tuple_list = [([], train, test) for train, test in tuple_list]
            self.logger.info(
                "Completed data split",
                extra={"context": {"strategy": "train_test", "folds": len(tuple_list)}}
            )

        if self.splitting_config.save_on_disk:
            sequence_kwargs = {
                "format": self.splitting_config.writer.format,
                "sequence_sep": self.splitting_config.writer.sequence_sep
            } if self.splitting_config.sequential else {}

            self.writer.write_tabular_split(
                fold_dataset=tuple_list,
                save_folder=self.splitting_config.save_folder,
                header=self.splitting_config.writer.header,
                columns=self.splitting_config.writer.columns,
                sep=self.splitting_config.writer.sep,
                ext=self.splitting_config.writer.ext,
                sequential=self.splitting_config.sequential,
                **sequence_kwargs
            )

        return tuple_list

    def handle_hierarchy(
        self,
        data: pd.DataFrame,
        cfg: SplittingSingleConfig,
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Handle the splitting logic based on the selected strategy.

        Args:
            data (pd.DataFrame): The dataset to be split.
            cfg (SplittingSingleConfig): Object containing the configuration for the current splitting.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list of (train, test) tuples.
        """
        data = data.reset_index(drop=True)
        tuple_list = []

        use_sessions = "sessionId" in data.columns
        working = self._build_session_proxy(data) if use_sessions else data

        # Factorizations of `working`'s users, shared by every step of this split, and
        # the test masks it produces (see `_split_tracked`), reused for the holdout stats
        self._factorized = (working, {})
        self._split_masks = []

        match cfg.strategy:
            case SplittingStrategy.FIXED_TS:
                if not self.has_real_timestamps:
                    raise ValueError(
                        f"'{cfg.strategy.value}' splitting requires real, cross-user-comparable "
                        f"timestamps, but the loaded data only carries a synthetic per-user ordering key "
                        f"(e.g. sequence data without real timestamps). "
                        f"Use 'temporal_holdout' instead, as it relies on each user's own order."
                    )
                if cfg.test_ratio is not None:
                    timestamp = float(data["timestamp"].quantile(1 - cfg.test_ratio))
                    tuple_list = self.splitting_passed_timestamp(working, timestamp)
                elif cfg.timestamp is not None:
                    self._check_timestamp_range(working, cfg.timestamp)
                    tuple_list = self.splitting_passed_timestamp(working, cfg.timestamp)
                else:
                    tuple_list = self.splitting_best_timestamp(
                        working,
                        cfg.min_below,
                        cfg.min_over
                    )

            case SplittingStrategy.TEMP_HOLDOUT:
                if cfg.test_ratio is not None:
                    tuple_list = self.splitting_temporal_holdout(
                        working,
                        cfg.test_ratio
                    )
                else:
                    n = self._count_users(working)
                    self._check_leave_n_out_range(working, cfg.leave_n_out, n)
                    tuple_list = self.splitting_temporal_leave_n_out(
                        working,
                        cfg.leave_n_out
                    )

            case SplittingStrategy.RAND_HOLDOUT:
                if cfg.test_ratio is not None:
                    tuple_list = self.splitting_random_subsampling_k_folds(
                        working,
                        1,
                        cfg.test_ratio
                    )
                else:
                    n = self._count_users(working, sort=True)
                    self._check_leave_n_out_range(working, cfg.leave_n_out, n)
                    tuple_list = self.splitting_random_subsampling_k_folds_leave_n_out(
                        working,
                        1,
                        cfg.leave_n_out
                    )

            case SplittingStrategy.RAND_SUB_SMP:
                if cfg.test_ratio is not None:
                    tuple_list = self.splitting_random_subsampling_k_folds(
                        working,
                        cfg.folds,
                        cfg.test_ratio
                    )
                else:
                    n = self._count_users(working, sort=True)
                    self._check_leave_n_out_range(working, cfg.leave_n_out, n)
                    tuple_list = self.splitting_random_subsampling_k_folds_leave_n_out(
                        working,
                        cfg.folds,
                        cfg.leave_n_out
                    )

            case SplittingStrategy.RAND_CV:
                tuple_list = self.splitting_k_folds(working, cfg.folds)

        if use_sessions:
            tuple_list = [
                self._expand_sessions(data, test_p)
                for _, test_p in tuple_list
            ]

        masks = (
            self._split_masks 
            if not use_sessions and len(self._split_masks) == len(tuple_list) 
            else None
        )
        for k, (_, test) in enumerate(tuple_list):
            self._log_holdout_stats(
                test, 
                working if masks is not None else None, 
                masks[k] if masks is not None else None
            )

        self._factorized, self._split_masks = None, []
        return tuple_list

    def _log_holdout_stats(
        self,
        test: pd.DataFrame,
        source: Optional[pd.DataFrame] = None,
        mask: Optional[Union[np.ndarray, pd.Series]] = None
    ):
        """Log the holdout's number of users, average length per user and time span.

        Args:
            test (pd.DataFrame): The holdout side of a split.
            source (pd.DataFrame, optional): The data `test` was split from, whose users
                are already factorized (see `_factorize_users`). Defaults to None.
            mask (Union[np.ndarray, pd.Series], optional): The boolean mask selecting
                `test` out of `source`. Defaults to None.
        """
        if source is not None and mask is not None:
            # Count from the source's codes, instead of hashing the holdout's ids again
            codes, n_codes = self._factorize_users(source)
            codes = codes[np.asarray(mask, dtype=bool)]
            n_users = int(np.count_nonzero(np.bincount(codes, minlength=n_codes)))
        else:
            n_users = test["userId"].nunique()
        self.logger.info(
            "Holdout statistics",
            extra={"context": {
                "users": int(n_users),
                "avg_holdout_len": float(len(test) / n_users) if n_users else 0.0,
                "time_span": float(test["timestamp"].max() - test["timestamp"].min()) if len(test) else 0.0
            }}
        )

    @staticmethod
    def _build_session_proxy(data: pd.DataFrame) -> pd.DataFrame:
        """Collapse interaction-level data into one row per (userId, sessionId), using
        each session's earliest timestamp as its representative order key. Running a
        splitting strategy on this proxy makes it operate on whole sessions instead of
        individual interactions.

        Args:
            data (pd.DataFrame): Interaction-level data with a `sessionId` column.

        Returns:
            pd.DataFrame: One row per (userId, sessionId), with the session's minimum timestamp.
        """
        return data.groupby(["userId", "sessionId"], as_index=False)["timestamp"].min()

    @staticmethod
    def _expand_sessions(
        data: pd.DataFrame,
        test_proxy: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Map a (train, test) split computed at session granularity back onto the
        original interaction-level data, so a whole session always lands on the same side.

        Args:
            data (pd.DataFrame): The original interaction-level data.
            test_proxy (pd.DataFrame): Session-level rows assigned to test.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: The (train, test) interaction-level data.
        """
        # Encode every (userId, sessionId) pair as a single integer key, through codes
        # shared by the data and the (session-level) test proxy, built from the data itself
        users, user_ids = pd.factorize(data["userId"])
        sessions, session_ids = pd.factorize(data["sessionId"])
        test_users = pd.Index(user_ids).get_indexer(test_proxy["userId"])
        test_sessions = pd.Index(session_ids).get_indexer(test_proxy["sessionId"])

        width = max(len(session_ids), 1)
        test_keys = test_users.astype(np.int64) * width + test_sessions
        row_keys = users.astype(np.int64) * width + sessions
        is_test = np.isin(row_keys, test_keys)

        test = data[is_test].reset_index(drop=True)
        train = data[~is_test].reset_index(drop=True)
        return train, test

    def splitting_temporal_holdout(
        self,
        d: pd.DataFrame,
        ratio: float
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Split the dataset using temporal hold-out strategy.

        Args:
            d (pd.DataFrame): The dataset to split.
            ratio (float): Ratio of data to assign to the test set.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list containing one (train, test) tuple.
        """
        codes, _ = self._factorize_users(d)
        user_threshold = np.floor(np.bincount(codes) * (1 - ratio)).astype(int)

        rank = rank_within_groups(codes, d['timestamp'].to_numpy())
        mask = rank > user_threshold[codes]

        return self._split_tracked(d, mask)

    def splitting_temporal_leave_n_out(
        self,
        d: pd.DataFrame,
        n: int
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Split the dataset by leaving the last n items (per user) as test data.

        Ties on the timestamp are ordered by row order, as every stable sort downstream
        (`Sessions`, `EvalTargets`, `Interactions`): among events sharing a timestamp,
        the last rows are the most recent ones, so they are the first left out.

        Args:
            d (pd.DataFrame): The dataset to split.
            n (int): Number of items per user to leave out for testing.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list containing one (train, test) tuple.
        """
        # Ascending rank with method='first' ranks ties in row order, so the top n
        # ranks are exactly the last n events of the user's time-ordered sequence
        codes, _ = self._factorize_users(d)
        user_size = np.bincount(codes)[codes]
        
        rank = rank_within_groups(codes, d['timestamp'].to_numpy())
        mask = rank > user_size - n

        return self._split_tracked(d, mask)

    def splitting_passed_timestamp(
        self,
        d: pd.DataFrame,
        timestamp: float
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Split the dataset based on a fixed timestamp threshold.

        Args:
            d (pd.DataFrame): The dataset to split.
            timestamp (float): Timestamp threshold to separate train and test sets.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list containing one (train, test) tuple.
        """
        mask = d['timestamp'] >= timestamp

        return self._split_tracked(d, mask)

    def splitting_best_timestamp(
        self,
        d: pd.DataFrame,
        min_below: int,
        min_over: int
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Split the dataset based on the best timestamp, i.e., the one that maximizes user coverage.

        Args:
            d (pd.DataFrame): The dataset to split.
            min_below (int): Minimum number of interactions before the timestamp. Defaults to 1.
            min_over (int): Minimum number of interactions after the timestamp. Defaults to 1.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list containing one (train, test) tuple.

        Raises:
            ValueError: If no valid timestamp is found for the split.
        """
        all_timestamps = np.sort(d["timestamp"].unique())

        # Every user's timestamps, sorted, laid out contiguously user after user
        codes, _ = self._factorize_users(d)
        timestamps = d["timestamp"].to_numpy()
        sorted_ts = timestamps[stable_group_order(codes, timestamps)]
        sizes = np.bincount(codes)
        starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))

        # Each eligible user's [start, end] interval, as positions in `all_timestamps`
        eligible = sizes >= (min_below + min_over + 1)
        start_idx = np.searchsorted(
            all_timestamps, sorted_ts[starts[eligible] + min_below], side="left"
        )
        end_idx = np.searchsorted(
            all_timestamps, sorted_ts[starts[eligible] + sizes[eligible] - min_over - 1], side="right"
        )

        # Every interval adds one vote to each of its timestamps: accumulate them
        # through a difference array (empty intervals add nothing, as an empty slice would)
        non_empty = end_idx > start_idx
        start_idx, end_idx = start_idx[non_empty], end_idx[non_empty]
        delta = np.zeros(len(all_timestamps) + 1, dtype=np.int64)
        np.add.at(delta, start_idx, 1)
        np.add.at(delta, end_idx, -1)
        counter_array = np.cumsum(delta[:-1]).astype(np.uint32)

        if counter_array.sum() == 0:
            raise ValueError("No valid timestamp found. Try lowering 'min_below' or 'min_over'.")

        max_votes = np.max(counter_array)
        max_indices = np.where(counter_array == max_votes)[0]
        best_ts = all_timestamps[max_indices[-1]]

        self.logger.info(
            "Selected best timestamp",
            extra={"context": {"best_timestamp": float(best_ts), "min_below": min_below, "min_over": min_over}}
        )
        return self.splitting_passed_timestamp(d, best_ts)

    def splitting_k_folds(
        self,
        d: pd.DataFrame,
        folds: int
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Perform K-Fold cross-validation splitting.

        Args:
            d (pd.DataFrame): The dataset to split.
            folds (int): Number of folds.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list of (train, test) tuples, one per fold.
        """
        def k_fold_list_generator(length):
            return np.arange(length) % folds

        return self._split_k_folds(d, k_fold_list_generator, folds)

    def splitting_random_subsampling_k_folds(
        self,
        d: pd.DataFrame,
        folds: int,
        ratio: float
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Perform random subsampling across multiple folds based on a test ratio.

        Args:
            d (pd.DataFrame): The dataset to split.
            folds (int): Number of folds. Defaults to 5.
            ratio (float): Proportion of data per fold to use as test set.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list of (train, test) tuples, one per fold.
        """
        def subsampling_list_generator(length: int) -> List[bool]:
            train = int(math.floor(length * (1 - ratio)))
            test = length - train
            list_ = [False] * train + [True] * test
            np.random.shuffle(list_)
            return list_

        return self._split_k_folds(d, subsampling_list_generator, folds, random_subsampling=True)

    def splitting_random_subsampling_k_folds_leave_n_out(
        self,
        d: pd.DataFrame,
        folds: int,
        n: int
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Perform random leave-n-out subsampling across multiple folds.

        Args:
            d (pd.DataFrame): The dataset to split.
            folds (int): Number of folds.
            n (int): Number of interactions per user to leave out for testing.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list of (train, test) tuples, one per fold.
        """
        def subsampling_leave_n_out_list_generator(length: int) -> List[bool]:
            test = n
            train = length - test
            list_ = [False] * train + [True] * test
            np.random.shuffle(list_)
            return list_

        return self._split_k_folds(d, subsampling_leave_n_out_list_generator, folds, random_subsampling=True)

    def _factorize_users(self, d: pd.DataFrame, sort: bool = False) -> Tuple[np.ndarray, int]:
        """Encode `userId` into local integer codes, to group rows by user without
        hashing or sorting the (possibly string) ids over and over. Within a
        `handle_hierarchy` call, the factorization of the data being split is computed
        once and shared by every step needing it (range check, split, holdout stats).

        Args:
            d (pd.DataFrame): The data, with a `userId` column.
            sort (bool): Whether codes follow the sorted order of the ids, the order
                `groupby("userId")` visits its groups in. Defaults to False.

        Returns:
            Tuple[np.ndarray, int]: The per-row codes and the number of distinct ids.
        """
        cache = self._factorized[1] if self._factorized is not None and self._factorized[0] is d else None
        if cache is not None:
            # Sorted codes serve unsorted requests too (any consistent coding does)
            hit = cache.get(sort) or (cache.get(True) if not sort else None)
            if hit is not None:
                return hit

        codes, uniques = pd.factorize(d["userId"], sort=sort)
        result = (codes, len(uniques))
        if cache is not None:
            cache[sort] = result
        return result

    def _count_users(self, d: pd.DataFrame, sort: bool = False) -> int:
        """Number of distinct user ids, as `d["userId"].nunique()`.

        Args:
            d (pd.DataFrame): The data, with a `userId` column.
            sort (bool): Factorize in sorted order (to share it with a later step
                needing it). Defaults to False.

        Returns:
            int: The number of distinct users.
        """
        return self._factorize_users(d, sort=sort)[1]

    def _split_tracked(
        self,
        data: pd.DataFrame,
        mask: Union[pd.Series, np.ndarray, List[Union[pd.Series, np.ndarray]]]
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """`_split_with_mask`, also recording the masks, so `handle_hierarchy` can
        derive the holdout statistics from the users already factorized.

        Args:
            data (pd.DataFrame): The dataset to be split.
            mask (Union[pd.Series, np.ndarray, List]): Boolean mask(s) of the test rows.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list of (train, test) tuples.
        """
        self._split_masks.extend(mask if isinstance(mask, list) else [mask])
        return self._split_with_mask(data, mask)

    def _split_k_folds(
        self,
        data: pd.DataFrame,
        generator: Callable,
        folds: int,
        random_subsampling: bool = False,
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Split the dataset into K folds for cross-validation.

        This method performs K-Fold splitting grouped by `userId`. For each group (i.e., user),
        it applies a generator function to assign entries to one of the K folds. It supports
        two modes of splitting:

        - **Standard K-Fold:** If `random_subsampling` is False, the generator should return an array
          of integers assigning each row to a fold index in `[0, folds-1]`.
        - **Random Subsampling:** If `random_subsampling` is True, the generator should return a boolean
          mask selecting entries for the current fold.

        Args:
            data (pd.DataFrame): The dataset to split.
            generator (callable): A function that generates either an array of fold assignments or a test mask.
            folds (int): Number of folds.
            random_subsampling (bool): If True, enables random subsampling mode. Defaults to False.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list of (train, test) tuples.

        Raises:
            ValueError: If `folds` or `generator` is None, or if required parameters are missing
                for the selected mode.
        """
        # Every user's row positions (in row order), so the generator is called exactly 
        # as many times, in the same order, and draws the same random numbers
        codes, n_users = self._factorize_users(data, sort=True)
        positions = np.argsort(codes, kind="stable")
        bounds = np.concatenate(([0], np.cumsum(np.bincount(codes, minlength=n_users))))

        mask_list = [np.zeros(len(data), dtype=bool) for _ in range(folds)]

        for b, e in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            idx = positions[b:e]
            if random_subsampling:
                for fold_id in range(folds):
                    mask = generator(len(idx))
                    mask_list[fold_id][idx[mask]] = True
            else:
                fold_ids = generator(len(idx))
                for fold_id in range(folds):
                    mask_list[fold_id][idx[fold_ids == fold_id]] = True

        return self._split_tracked(data, mask_list)

    @staticmethod
    def _split_with_mask(
        data: Union[pd.DataFrame, List[pd.DataFrame]],
        mask: Union[pd.Series, List[pd.Series]],
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Split a dataset (or list of datasets) into train and test sets
        based on a boolean mask (or list of masks).

        For each mask provided, it selects the rows where the mask is True as the test set,
        and the complement as the train set. If multiple masks are provided, a corresponding
        train/test pair is generated for each.

        Args:
            data (pd.DataFrame | list[pd.DataFrame]): The dataset(s) to be split.
            mask (pd.Series | list[pd.Series]): Boolean mask(s) indicating test samples.

        Returns:
            List[Tuple[pd.DataFrame, pd.DataFrame]]: A list of (train, test) tuples.

        Notes:
            - If a single DataFrame and a single mask are provided, the result will be a single (train, test) tuple.
            - If multiple masks are provided, `data` is assumed to be a single DataFrame reused across splits.
        """
        tuple_list = []
        if not isinstance(mask, list):
            mask = [mask]
        for m in mask:
            test = data[m].reset_index(drop=True)
            train = data[~m].reset_index(drop=True)
            tuple_list.append((train, test))
        return tuple_list

    @staticmethod
    def _check_timestamp_range(df: pd.DataFrame, timestamp: float):
        """Validate that `timestamp` falls within the range
        corresponding to 10% to 90% of the total number of interactions.

        Args:
            df (pd.DataFrame): DataFrame containing a 'timestamp' column.
            timestamp (float): Timestamp value to validate.

        Raises:
            ValueError: If `timestamp` is outside the computed range.
        """
        interaction_count = len(df)

        if 'timestamp' in list(df.columns):
            df_sorted = df.sort_values('timestamp')

            lower_idx = int(interaction_count * 0.1)
            upper_idx = int(interaction_count * 0.9)

            min_timestamp = df_sorted.iloc[lower_idx]['timestamp']
            max_timestamp = df_sorted.iloc[upper_idx]['timestamp']

            check_range('timestamp', timestamp, min_timestamp, max_timestamp)

    @staticmethod
    def _check_leave_n_out_range(df: pd.DataFrame, leave_n_out: int, user_count: Optional[int] = None):
        """Validate that `leave_n_out` falls within 1
        and 90% of the average number of interactions per user.

        Args:
            df (pd.DataFrame): DataFrame containing a 'userId' column.
            leave_n_out (int): Number of items to leave out for test.
            user_count (int, optional): The number of distinct users of `df`, when
                already known. Defaults to None.

        Raises:
            ValueError: If `leave_n_out` is outside the computed range.
        """
        if user_count is None:
            user_count = df['userId'].nunique()
        interaction_count = len(df)

        min_leave_n_out = 1
        max_leave_n_out = math.floor(0.9 * interaction_count / user_count)

        check_range('leave_n_out', leave_n_out, min_leave_n_out, max_leave_n_out)
