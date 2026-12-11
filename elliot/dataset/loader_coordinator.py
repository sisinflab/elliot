from typing import Any, Callable, Iterable, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd

from elliot.namespace import ExperimentConfig, DataConfig
from elliot.dataset import stable_group_order
from elliot.dataset.modular_loaders import SideInformation
from elliot.dataset.splitting import Splitter
from elliot.dataset.prefiltering import PreFilter
from elliot.dataset.dataset import DataSet
from elliot.utils.enums import DataLoadingStrategy, SessionStrategy
from elliot.utils.read import Reader
from elliot.utils import logging
from elliot.utils.registry import side_info_registry


class DataSetLoader:
    """The DataSetLoader class is responsible for loading and preparing datasets for training,
    validation, and testing.

    It supports multiple loading strategies, handles both interactions and sequential data
    and integrates optional pre-filtering and side information loading.
    The final output is a list of `DataSet` objects, ready to be consumed by the recommendation pipeline.

    Args:
        config (ExperimentConfig): Experiment configuration object.

    Supported Loading Strategies:

    - `fixed`: Load train/test/(optional) validation sets from files.
    - `hierarchy`: Load multiple folds from a nested directory structure.
    - `dataset`: Load a single dataset and later applies pre-filtering and splitting.

    To configure the data loading, include the appropriate
    settings in the configuration file using the pattern shown below.

    .. code:: yaml

      data_config:
        strategy: dataset|fixed|hierarchy
        sequential: True|False
        session_strategy: flat|session_only
        data_folder: this/is/the/path
        dataset_path: this/is/the/path
        side_information:
          - dataloader: FeatureLoader1
            map: this/is/the/path.tsv
            features: this/is/the/path.tsv
            properties: this/is/the/path.conf
          - dataloader: FeatureLoader2
            folder_map_features: this/is/the/path/folder
        remove_duplicate_interactions: True|False
      binarize: True|False
    """

    data_config: DataConfig
    dataframe: Union[list, pd.DataFrame]
    side_information: Optional[SideInformation] = None

    # Inactivity threshold (in seconds) marking the start of a new session when
    # segmenting non-sequential interactions that carry a real timestamp
    SESSION_GAP_SECONDS = 1800

    def __init__(self, config: ExperimentConfig):
        self.logger = logging.get_logger(self.__class__.__name__)
        self.reader = Reader(self.logger)

        # Initializing variables
        self.config: ExperimentConfig = config
        self.data_config = config.data_config

        self._users: Set[Any] = set()
        self._items: Set[Any] = set()

        self.has_real_timestamps: bool = True

        # Default to align side information with the observed training set when present
        if self.data_config.side_information:
            self.config.align_side_with_train = True

        if self.config.config_test:
            return

        self._load_main_data()
        self._init_side_information()
        self._preprocess_data()

    def _load_main_data(self):
        """Load user-item interaction data according to the selected strategy, then
        clean it and discover the shared users/items universe (`self._users`/
        `self._items`) it defines.
        """
        reader_config = self.data_config.reader
        sequential = self.data_config.sequential

        read_kwargs = dict(
            header=reader_config.header,
            columns=reader_config.column_names(),
            datatypes=reader_config.column_dtypes(),
            sep=reader_config.sep,
            encoding=reader_config.encoding
        )
        if sequential:
            read_kwargs.update(
                format=reader_config.format,
                sequence_sep=reader_config.sequence_sep,
                track_source_rows=True,
            )

        callback_fn = (
            self._rename_cols_and_binarize_sequence
            if sequential else self._rename_cols_and_binarize
        )

        match self.data_config.strategy:

            # Classic train/test(/val) split, already on disk
            case DataLoadingStrategy.FIXED:
                self.dataframe = self.reader.read_tabular_split(
                    read_folder=self.data_config.data_folder,
                    sequential=sequential,
                    ext=reader_config.ext,
                    callback_fn=callback_fn,
                    **read_kwargs
                )

            # Nested per-fold train/test(/val) split, already on disk
            case DataLoadingStrategy.HIERARCHY:
                self.dataframe = self.reader.read_tabular_split(
                    read_folder=self.data_config.data_folder,
                    hierarchical=True,
                    sequential=sequential,
                    ext=reader_config.ext,
                    callback_fn=callback_fn,
                    **read_kwargs
                )

            # Single dataset file; splitting happens later, in build()
            case DataLoadingStrategy.DATASET:
                read_fn = self.reader.read_sequence_tabular if sequential else self.reader.read_tabular
                self.dataframe = read_fn(
                    path=self.data_config.dataset_path,
                    callback_fn=callback_fn,
                    **read_kwargs
                )

        self._process(self._filter_nan)

        # Remove duplicates, if configured
        if self.data_config.remove_duplicates:
            self._process(self._filter_duplicates)

        # Skip collecting users and items ids if it is not necessary
        if not self.data_config.side_information:
            return

        users, items = set(), set()
        df = self.dataframe

        # FIXED/HIERARCHY strategies return a list of (folds, train, test) tuples
        # (one per test fold): union the users/items of the first test fold's train
        # (already the train + val union, see `Reader.read_tabular_split`) and test
        if isinstance(df, list):
            _, train, test = df[0]
            users |= set(test["userId"].unique())
            items |= set(test["itemId"].unique())

            users |= set(train["userId"].unique())
            items |= set(train["itemId"].unique())

        # DATASET strategy: a single DataFrame, split later on
        else:
            users = set(df["userId"].unique())
            items = set(df["itemId"].unique())

        self._users = users
        self._items = items

    @staticmethod
    def _resolve_current_names(
        requested: List[Union[str, int]],
        data_columns: Iterable
    ) -> List[Union[str, int]]:
        """Resolve requested column identifiers against the columns actually present
        in a DataFrame. Positional (int) identifiers are replaced, in order, with the
        corresponding column label found in `data_columns`.
        Name-based identifiers are left untouched.

        Args:
            requested (List[Union[str, int]]): The originally requested column identifiers,
                in the order they are expected to appear in `data_columns`.
            data_columns (Iterable): The columns of the DataFrame produced by the reader.

        Returns:
            List[Union[str, int]]: The resolved column identifiers.
        """
        col_iter = iter(data_columns)
        return [next(col_iter) if isinstance(c, int) else c for c in requested]

    def _rename_cols_and_binarize(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Rename the configured columns to their canonical names, fall back to a
        synthetic per-user order key when no real timestamp is available, and
        binarize the rating when requested (or absent).

        Args:
            data (pd.DataFrame): The just-read, not-yet-renamed interactions.
            **kwargs (Any): Unused; accepted so this can be used as a reader
                `callback_fn` regardless of the extra keyword arguments it forwards.

        Returns:
            pd.DataFrame: The interactions, with canonical column names.

        Raises:
            KeyError: If either the user or item column is missing after renaming.
        """
        names = ["userId", "itemId", "rating", "timestamp"]
        current_names = self._resolve_current_names(self.data_config.reader.column_names(), data.columns)

        # Build a rename map from whatever columns are actually present to canonical names
        col_mapping = {c: names[i] for i, c in enumerate(current_names) if c in data.columns}

        cols_to_use = list(col_mapping.values())
        data.rename(columns=col_mapping, inplace=True)
        data = data[cols_to_use]

        # Both user and item columns are mandatory
        if any(c not in data.columns for c in ("userId", "itemId")):
            raise KeyError("Missing some required columns: 'userId' or 'itemId'.")

        if "timestamp" not in data.columns:
            # No real timestamp is available: fall back to each interaction's position
            # within its user's history as a synthetic order key, mirroring the sequential
            # loader, so order-aware splitting strategies keep working on relative order alone
            data["timestamp"] = data.groupby("userId").cumcount()
            self.has_real_timestamps = False

        if self.config.binarize == True or "rating" not in data.columns:
            data["rating"] = 1.0

        return data

    def _rename_cols_and_binarize_sequence(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Rename the configured columns to their canonical names, derive a
        `sessionId` from each source row when `session_strategy` is SESSION_ONLY
        (flattening a user's rows into a single sequence under FLAT instead), fall
        back to a synthetic per-user order key when no real timestamp is available,
        and mark every interaction as implicit feedback.

        Args:
            data (pd.DataFrame): The just-read, not-yet-renamed sequential interactions.
            **kwargs (Any): Unused; accepted so this can be used as a reader
                `callback_fn` regardless of the extra keyword arguments it forwards.

        Returns:
            pd.DataFrame: The interactions, with canonical column names.

        Raises:
            KeyError: If either the user or item column is missing after renaming.
        """
        reader_config = self.data_config.reader
        columns = reader_config.columns

        # itemId is already produced by `read_sequence_tabular`; only user/timestamp need renaming
        requested = [columns.user_id_col]
        if reader_config.format == "inline" and columns.timestamp_col is not None:
            requested.append(columns.timestamp_col)

        names = ["userId", "timestamp"]
        current_names = self._resolve_current_names(requested, data.columns)

        # Build a rename map from whatever columns are actually present to canonical names
        col_mapping = {c: names[i] for i, c in enumerate(current_names) if c in data.columns}

        data = data.rename(columns=col_mapping)

        if (
            "_sourceRow" in data.columns
            and self.data_config.session_strategy == SessionStrategy.SESSION_ONLY
        ):
            # Each raw source row is a distinct session for its user: number sessions
            # 0, 1, 2, ... per user, in the order they appear in the source file.
            # Under FLAT, a user's rows are instead flattened together into a single
            # sequence (no sessionId)
            data["sessionId"] = data.groupby("userId")["_sourceRow"].transform(
                lambda s: pd.factorize(s)[0]
            )

        cols_to_use = ["userId", "itemId"] + (["timestamp"] if "timestamp" in data.columns else [])
        if "sessionId" in data.columns:
            cols_to_use.append("sessionId")
        data = data[cols_to_use]

        # Both user and item columns are mandatory
        if any(c not in data.columns for c in ("userId", "itemId")):
            raise KeyError("Missing some required columns: 'userId' or 'itemId'.")

        if "timestamp" not in data.columns:
            # No real timestamp is available (e.g. "wide" format, or "inline" without a
            # configured timestamp column): fall back to each item's position within its
            # user's sequence as a synthetic order key
            data["timestamp"] = data.groupby("userId").cumcount()
            self.has_real_timestamps = False

        # Sequential data carries no explicit feedback: always treat it as implicit
        data["rating"] = 1.0

        return data

    def _init_side_information(self):
        """Pre-load side information (e.g., user/item features) using custom dataloaders
        defined in config.
        """
        # Instantiate every configured side-info loader via the registry
        side_info_objs = {}
        for side in self.data_config.side_information:
            side_obj = side_info_registry.get(
                name=side.dataloader,
                users=self._users,
                items=self._items,
                ns=side,
                logger=self.logger
            )
            side_info_objs[side_obj.name] = side_obj

        if side_info_objs:
            self.side_information = SideInformation(side_info_objs)

    def _preprocess_data(self):
        """Apply user/item filtering based on side information, and basic cleanup.
        Perform optional pre-filtering, then optional session segmentation.
        """
        self._intersect_users_items()

        # Without side information the shared universe is exactly the users/items of the
        # data it was discovered from, so the filter would keep every row: only its index
        # reset is needed
        if self.side_information is None:
            self._process(self._reset_index)
        else:
            self._process(self._filter_users_and_items)

        # Pre-filtering only applies to a single, not-yet-split dataset
        if self.data_config.strategy == DataLoadingStrategy.DATASET:
            prefilter = PreFilter(self.dataframe, self.config.prefiltering)
            self.dataframe = prefilter.filter()

        should_segment = (
            self.data_config.session_strategy == SessionStrategy.SESSION_ONLY
            and not self.data_config.sequential
            and self.has_real_timestamps
        )
        if should_segment:
            # FIXED/HIERARCHY already come as a list of independently pre-split
            # DataFrames (one per train/test/validation file): `_process` segments
            # each of them on its own, so sessions never need to reconcile ids
            # across files that were split ahead of time on disk
            self._process(self._segment_sessions_by_time_gap)

    def _intersect_users_items(self):
        """Narrow the shared users/items universe down to the intersection of the base
        train/eval data and every configured loader's own discovered domain.
        Every loader, and the shared dataframe itself (via `self._users`/`self._items`,
        consumed by `_filter_users_and_items`), end up aligned to this same intersection.

        Raises:
            ValueError: If `users` or `items` become empty after intersecting with a 
                loader's own domain.
        """
        if not self.side_information:
            return

        users, items = self._users, self._items

        # Narrow down to the intersection of every loader's own discovered domain
        for side_obj in self.side_information.values():
            mapped_users, mapped_items = side_obj.get_mapped()
            users &= mapped_users
            items &= mapped_items
            if not users or not items:
                raise ValueError(
                    f"Side-information loader '{side_obj.name}' shares no users or items with "
                    f"the dataset: check its file paths, and that its users or items ids are "
                    f"written exactly as in the dataset (ids are matched as strings)."
                )
        self._users, self._items = users, items

        # Propagate the final intersection back to each loader
        for side_obj in self.side_information.values():
            side_obj.filter(users, items)

    def _process(self, proc_fn: Callable[[pd.DataFrame], pd.DataFrame]):
        """Process all loaded DataFrames applying the provided function.

        Args:
            proc_fn (Callable[[pd.DataFrame], pd.DataFrame]): Processing function applied
                to every non-None DataFrame in `self.dataframe` (either a single
                DataFrame or the fixed/hierarchical fold structure).
        """
        def process(df): return proc_fn(df) if df is not None else None

        if isinstance(self.dataframe, list):
            new_dataframe = []
            for folds, tr, te in self.dataframe:
                test = process(te)
                train = process(tr)
                folds = [(process(tr_), process(va)) for tr_, va in folds]
                new_dataframe.append((folds, train, test))
            self.dataframe = new_dataframe
        else:
            self.dataframe = process(self.dataframe)

    def _filter_nan(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply basic cleanup to a single DataFrame, i.e., impute missing values in
        the 'timestamp' column (if present) and drop rows still carrying a NaN.

        Args:
            df (pd.DataFrame): The DataFrame to clean.

        Returns:
            pd.DataFrame: Cleaned DataFrame.
        """
        # Impute missing timestamps with the column mean before dropping other NaNs
        mean_imputing_feats = ["timestamp"]
        for feat in mean_imputing_feats:
            if feat in list(df.columns):
                df[feat] = df[feat].fillna(df[feat].mean())

        df.dropna(inplace=True)
        return df

    def _filter_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep a single row per (userId, itemId) pair, resolving repeats to the most
        recent one by timestamp when a `timestamp` column is present, otherwise to the
        last one in the dataframe's own row order.

        Args:
            df (pd.DataFrame): The DataFrame to deduplicate.

        Returns:
            pd.DataFrame: The same data, with only the last occurrence of each
                (userId, itemId) pair kept, in its original row order.
        """
        ordered = df.sort_values("timestamp", kind="stable") if "timestamp" in df.columns else df
        keep_index = ordered.drop_duplicates(subset=["userId", "itemId"], keep="last").index
        return df[df.index.isin(keep_index)]

    def _filter_users_and_items(self, df: pd.DataFrame) -> pd.DataFrame:
        """Restrict a DataFrame to interactions whose user and item both belong to
        the shared `self._users`/`self._items` universe.

        Args:
            df (pd.DataFrame): The DataFrame to filter.

        Returns:
            pd.DataFrame: The filtered DataFrame.
        """
        df = df[df["userId"].isin(self._users) & df["itemId"].isin(self._items)].reset_index(drop=True)
        return df

    @staticmethod
    def _reset_index(df: pd.DataFrame) -> pd.DataFrame:
        """Give a DataFrame a fresh `RangeIndex`, as `_filter_users_and_items` does,
        skipping the copy when it already has one.

        Args:
            df (pd.DataFrame): The DataFrame to re-index.

        Returns:
            pd.DataFrame: The DataFrame, with a `RangeIndex` starting at 0.
        """
        if df.index.equals(pd.RangeIndex(len(df))):
            return df
        return df.reset_index(drop=True)

    def _segment_sessions_by_time_gap(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign a `sessionId` to each interaction, starting a new session for a user
        whenever the gap since their previous interaction exceeds `SESSION_GAP_SECONDS`.
        Only called when `data_config.session_strategy` is SESSION_ONLY.

        Args:
            df (pd.DataFrame): Interaction data with real, cross-user-comparable timestamps.

        Returns:
            pd.DataFrame: The same data, with an added `sessionId` column.
        """
        # Order rows chronologically per user (ties in row order), working on local
        # integer user codes rather than sorting by the (possibly string) ids
        users, _ = pd.factorize(df["userId"])
        timestamps = df["timestamp"].to_numpy(dtype=np.float64)
        order = stable_group_order(users, timestamps)
        sorted_users, sorted_ts = users[order], timestamps[order]

        # A new session starts whenever the gap from the user's previous interaction
        # exceeds the inactivity threshold (never on a user's first interaction)
        is_new_session = np.zeros(len(order), dtype=bool)
        is_new_session[1:] = (
            (sorted_users[1:] == sorted_users[:-1]) &
            (np.diff(sorted_ts) > self.SESSION_GAP_SECONDS)
        )

        # Per-user cumulative sum of new-session flags gives each row its session index
        cumulative = np.cumsum(is_new_session)
        is_user_start = np.ones(len(order), dtype=bool)
        is_user_start[1:] = sorted_users[1:] != sorted_users[:-1]
        starts = np.flatnonzero(is_user_start)
        offset = np.repeat(cumulative[starts], np.diff(np.append(starts, len(order))))

        session_id = np.empty(len(order), dtype=np.int64)
        session_id[order] = cumulative - offset

        df = df.copy()
        df["sessionId"] = session_id
        return df

    def _drop_single_session_users(self):
        """Drop users left with fewer than two sessions, since a session-aware split
        can never carve both a train and a test portion out of a single session.
        No-op when the data carries no `sessionId`, i.e. whenever `data_config.session_strategy`
        is FLAT (segmentation was skipped) or, for non-sequential data, when there is no real
        timestamp to segment on.
        """
        df = self.dataframe
        if "sessionId" not in df.columns:
            return

        # Count each user's distinct sessions on local integer codes
        # (missing ids are coded -1 and, as in `groupby`/`nunique`, never counted)
        users, user_ids = pd.factorize(df["userId"])
        sessions, session_ids = pd.factorize(df["sessionId"])
        valid = (users >= 0) & (sessions >= 0)

        width = max(len(session_ids), 1)
        pairs = np.unique(users[valid].astype(np.int64) * width + sessions[valid])
        n_sessions = np.bincount(pairs // width, minlength=len(user_ids))

        keep_user = n_sessions >= 2
        dropped = int((~keep_user).sum())

        if dropped:
            self.logger.info(
                "Dropping users with fewer than two sessions",
                extra={"context": {"dropped_users": dropped}}
            )
            keep_row = (users >= 0) & keep_user[np.maximum(users, 0)]
            self.dataframe = df[keep_row].reset_index(drop=True)

    def build(self) -> Tuple[List[List[DataSet]], List[DataSet]]:
        """Split (if needed) the loaded data and wrap every resulting train/eval pair
        into a `DataSet`, one per (test fold, validation fold).

        Returns:
            Tuple[List[List[DataSet]], List[DataSet]]: `(train_val_data, main_data)`,
                where `main_data[p1]` is the test-fold `DataSet` and
                `train_val_data[p1]` lists that test fold's validation-fold `DataSet`s
                (falling back to `[main_data[p1]]` when there are none).
        """
        # FIXED/HIERARCHY strategies are already split; only DATASET needs splitting here
        if self.data_config.strategy != DataLoadingStrategy.DATASET:
            tuple_list = self.dataframe
        else:
            self._drop_single_session_users()
            self.logger.info("There will be the splitting")
            splitter = Splitter(
                self.dataframe,
                self.config.splitting,
                self.config.random_seed,
                has_real_timestamps=self.has_real_timestamps
            )
            tuple_list = splitter.process_splitting()

        # Multiple folds can't be paired for significance testing
        if len(tuple_list) > 1:
            self.logger.warning(
                "You are using a splitting strategy with folds. "
                "Paired TTest and Wilcoxon Test are not available!"
            )
            self.config.evaluation.paired_ttest = {}
            self.config.evaluation.wilcoxon_test = {}

        train_val_data, main_data = [], []

        for p1, (folds, original_train, test) in enumerate(tuple_list):
            # Test level
            self.logger.info(f"Test Fold {p1}")

            test_data_object = DataSet(
                config=self.config,
                train_data=original_train,
                eval_data=test,
                side_info=self.side_information,
                evaluation_set="test",
                fold_index=(p1, None)
            )
            main_data.append(test_data_object)

            val_list = []

            for p2, (train, val) in enumerate(folds):
                # Validation level
                self.logger.info(f"Test Fold {p1} - Validation Fold {p2}")

                val_data_object = DataSet(
                    config=self.config,
                    train_data=train,
                    eval_data=val,
                    side_info=self.side_information,
                    evaluation_set="validation",
                    fold_index=(p1, p2)
                )

                val_list.append(val_data_object)

            # No validation folds configured: evaluate directly against the test fold
            if not val_list:
                val_list = [test_data_object]

            train_val_data.append(val_list)

        return train_val_data, main_data


def build_mock_dataset(config: ExperimentConfig) -> Tuple[List[List[DataSet]], List[DataSet]]:
    """Build a single `DataSet` wrapping random train/test interactions, for
    lightweight tests/config checks that need a `DataSet` shape without a real
    dataset on disk.

    Args:
        config (ExperimentConfig): Experiment configuration object.

    Returns:
        Tuple[List[List[DataSet]], List[DataSet]]: `([[test_data_object]],
            [test_data_object])`, mirroring `DataSetLoader.build()`'s return shape.
    """
    names = ["userId", "itemId", "rating"]
    np.random.seed(config.random_seed)

    # Random synthetic interactions, just to exercise the DataSet shape
    train = np.hstack((
        np.random.randint(0, 5 * 20, size=(5 * 20, 2)),
        np.random.randint(0, 2, size=(5 * 20, 1))
    ))
    test = np.hstack((
        np.random.randint(0, 5 * 20, size=(5 * 20, 2)),
        np.random.randint(0, 2, size=(5 * 20, 1))
    ))

    train = pd.DataFrame(np.array(train), columns=names)
    test = pd.DataFrame(np.array(test), columns=names)

    test_data_object = DataSet(
        config=config,
        train_data=train,
        eval_data=test,
        side_info=None
    )

    return [[test_data_object]], [test_data_object]
