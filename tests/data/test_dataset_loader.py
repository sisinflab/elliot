import pandas as pd
import pytest

from elliot.dataset import DataSetLoader, Splitter
from elliot.namespace import build_namespace
from elliot.utils.enums import SessionStrategy
from elliot.utils.folder import path_joiner

from tests import build_folds
from tests.data import params_dataset_loader_fail as p, data_folder, dataset_path

current_path = path_joiner(__file__)


def get_loader(config_dict):
    config_data = {
        "experiment": config_dict
    }
    config = build_namespace(config_path=current_path, config_data=config_data)
    return DataSetLoader.from_config(config)

def load_data(config_dict):
    loader = get_loader(config_dict)
    return loader.dataframe


_flat = {"reader": {"header": True}}
_sequential = {"sequential": True, "reader": {"format": "inline"}}


class TestDataSetLoader:

    @pytest.mark.parametrize("dataset,data_config", [
        ("fixed_strategy", _flat), ("fixed_strategy_sequential", _sequential)
    ])
    def test_fixed(self, dataset, data_config):
        config = {
            "dataset": dataset,
            "data_config": {
                "strategy": "fixed",
                "data_folder": data_folder,
                **data_config
            }
        }

        df = load_data(config)

        folds, train, test = df[0]
        assert folds == []
        assert train.shape[0] == 45
        assert test.shape[0] == 5

    @pytest.mark.parametrize("dataset,data_config", [
        ("fixed_strategy_with_validation", _flat), ("fixed_strategy_with_validation_sequential", _sequential)
    ])
    def test_fixed_with_validation(self, dataset, data_config):
        config = {
            "dataset": dataset,
            "data_config": {
                "strategy": "fixed",
                "data_folder": data_folder,
                **data_config
            }
        }

        df = load_data(config)

        folds, train, test = df[0]
        assert len(folds) == 1
        assert folds[0][0].shape[0] == 40
        assert folds[0][1].shape[0] == 5
        # The test fold trains on train + validation
        assert train.shape[0] == 45
        assert test.shape[0] == 5

    @pytest.mark.parametrize("dataset,data_config", [
        ("hierarchy_strategy", {}), ("hierarchy_strategy_sequential", _sequential)
    ])
    def test_hierarchy(self, dataset, data_config):
        config = {
            "dataset": dataset,
            "data_config": {
                "strategy": "hierarchy",
                "data_folder": data_folder,
                **data_config
            }
        }

        df = load_data(config)

        folds, train, test = df[0]
        assert folds[0][0].shape[0] == 40
        assert folds[0][1].shape[0] == 5
        assert folds[1][0].shape[0] == 40
        assert folds[1][1].shape[0] == 5
        assert train.shape[0] == 45
        assert test.shape[0] == 5

        folds, train, test = df[1]
        assert folds == []
        assert train.shape[0] == 45
        assert test.shape[0] == 5

    def test_hierarchy_single_validation_fold(self):
        config = {
            "dataset": "hierarchy_strategy_single_val",
            "data_config": {
                "strategy": "hierarchy",
                "data_folder": data_folder
            }
        }

        loader = get_loader(config)

        # The test fold trains on train + validation
        folds, train, test = loader.dataframe[0]
        assert len(folds) == 1
        assert train.shape[0] == 45
        assert test.shape[0] == 5

        _, main_data = loader.build()
        assert main_data[0].train_set.dataframe.shape[0] == 45

    @pytest.mark.parametrize("dataset,data_config", [
        ("dataset_strategy", _flat), ("dataset_strategy_sequential", _sequential)
    ])
    def test_dataset(self, dataset, data_config):
        config = {
            "dataset": dataset,
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path(),
                **data_config
            }
        }

        df = load_data(config)

        assert df.shape[0] == 50

    def test_explicit_arguments(self):
        splitting = {"test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2}}
        data_config = {"strategy": "dataset", "dataset_path": dataset_path(), "reader": {"header": True}}
        config = build_namespace(config_path=current_path, config_data={
            "experiment": {"dataset": "dataset_strategy", "data_config": data_config, "splitting": splitting}
        })

        # Built without an experiment configuration, from the sections it reads
        loader = DataSetLoader({**data_config, "dataset_path": dataset_path().format("dataset_strategy")})
        splits = Splitter(loader.dataframe, splitting, seed=42).process_splitting()

        (_, expected), (_, actual) = build_folds(DataSetLoader.from_config(config), config), loader.build(splits)
        expected_train, actual_train = expected[0].train_set.dataframe, actual[0].train_set.dataframe
        pd.testing.assert_frame_equal(actual_train, expected_train)
        assert actual[0].get_mappings() == expected[0].get_mappings()

    def test_filter_nan(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("filter_nan"),
                "reader": {"header": True}
            }
        }

        df = load_data(config)

        assert df.shape[0] == 2
        assert df.duplicated().sum() == 0
        assert not df["timestamp"].isna().any()

    def test_filter_duplicates_when_flag_enabled(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("filter_duplicates"),
                "remove_duplicates": True,
                "reader": {"header": True}
            }
        }

        df = load_data(config)

        assert len(df) == 5
        assert not df.duplicated(subset=["userId", "itemId"]).any()

        by_pair = df.set_index(["userId", "itemId"])
        assert by_pair.loc[("1", "1"), "rating"] == 5  # kept: timestamp 20 > 5
        assert by_pair.loc[("2", "1"), "rating"] == 1  # kept: timestamp 50 > 2
        assert by_pair.loc[("1", "2"), "rating"] == 2
        assert by_pair.loc[("2", "2"), "rating"] == 4
        assert by_pair.loc[("3", "3"), "rating"] == 1

    def test_keep_duplicates_when_flag_disabled(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("filter_duplicates"),
                "reader": {"header": True}
            }
        }

        df = load_data(config)

        assert len(df) == 7


class TestDataSetLoaderFailures:

    def test_invalid_data_config(self):
        # Sections are validated as in an experiment configuration
        with pytest.raises(AttributeError, match="dataset_path"):
            DataSetLoader({"strategy": "dataset"})

    def test_data_config_of_other_type(self):
        with pytest.raises(TypeError):
            DataSetLoader(dataset_path())

    def test_single_dataset_without_splits(self):
        data_config = {"strategy": "dataset", "dataset_path": dataset_path().format("dataset_strategy"), "reader": {"header": True}}

        # A single dataset is split apart, by a `Splitter`
        with pytest.raises(ValueError, match="Splitter"):
            DataSetLoader(data_config).build()

    @pytest.mark.parametrize("params", p["invalid_fixed"])
    def test_invalid_or_missing_params_fixed(self, params):
        config = {
            "dataset": "fixed_strategy",
            "data_config": {
                "strategy": "fixed",
                **({"data_folder": params["data_folder"]} if params["data_folder"] is not None else {}),
                "sequential": params["sequential"]
            }
        }

        with pytest.raises((FileNotFoundError, ValueError, AttributeError)):
            load_data(config)

    @pytest.mark.parametrize("params", p["invalid_dataset"])
    def test_invalid_or_missing_params_dataset(self, params):
        config = {
            "dataset": "fixed_strategy",
            "data_config": {
                "strategy": "dataset",
                **({"dataset_path": params["dataset_path"]} if params["dataset_path"] is not None else {}),
                "sequential": params["sequential"]
            }
        }

        with pytest.raises((FileNotFoundError, ValueError, AttributeError)):
            load_data(config)

    @pytest.mark.parametrize("params", p["invalid_strategy"])
    def test_invalid_or_missing_strategy(self, params):
        config = {
            "dataset": "dataset_strategy",
            "data_config": {
                **({"strategy": params["strategy"]} if params["strategy"] is not None else {}),
                "dataset_path": dataset_path(),
                "sequential": params["sequential"]
            }
        }

        with pytest.raises(ValueError):
            load_data(config)

    def test_missing_required_column(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("missing_required_column"),
                "reader": {"header": True}
            }
        }

        with pytest.raises(KeyError):
            load_data(config)


class TestSequenceProcessing:

    def test_sequential_respects_explicit_flat(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("sequence_wide"),
                "sequential": True,
                "session_strategy": "flat",
                "reader": {"header": False}
            }
        }

        loader = get_loader(config)

        assert loader.data_config.session_strategy == SessionStrategy.FLAT
        assert "sessionId" not in loader.dataframe.columns

    def test_sequential_session_only_drops_single_row_users(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("sequence_wide"),
                "sequential": True,
                "session_strategy": "session_only",
                "reader": {"header": False}
            }
        }

        loader = get_loader(config)
        df = loader.dataframe

        assert list(df.columns) == ["userId", "itemId", "sessionId", "timestamp", "rating"]
        # A session per row (`test_multi_row_user_session_only`): every user has a
        # single row, a single session, which can never be split
        assert df.empty

    def test_wide_synthesizes_order_key(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("sequence_wide"),
                "sequential": True,
                "reader": {"header": False}
            }
        }

        loader = get_loader(config)
        df = loader.dataframe

        assert loader.has_real_timestamps is False
        assert df.shape[0] == 12
        assert list(df.columns) == ["userId", "itemId", "timestamp", "rating"]
        assert (df["rating"] == 1.0).all()

        u1 = df[df["userId"] == "1"].sort_values("timestamp")
        assert list(u1["itemId"]) == ["1", "2", "3", "4", "5"]
        assert list(u1["timestamp"]) == [0, 1, 2, 3, 4]

    def test_inline_with_real_timestamp(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("sequence_inline"),
                "sequential": True,
                "reader": {"format": "inline"}
            }
        }

        loader = get_loader(config)
        df = loader.dataframe

        assert loader.has_real_timestamps is True
        assert df.shape[0] == 12
        u1 = df[df["userId"] == "1"]
        u2 = df[df["userId"] == "2"]
        u3 = df[df["userId"] == "3"]
        assert not u1.empty and not u2.empty
        assert (u1["timestamp"] == 10).all()
        assert (u2["timestamp"] == 20).all()
        assert (u3["timestamp"] == 30).all()

    def test_inline_without_timestamp(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("sequence_inline_no_timestamp"),
                "sequential": True,
                "reader": {"format": "inline"}
            }
        }

        loader = get_loader(config)
        df = loader.dataframe

        assert loader.has_real_timestamps is False
        u1 = df[df["userId"] == "1"].sort_values("timestamp")
        assert list(u1["itemId"]) == ["1", "2", "3", "4", "5"]
        assert list(u1["timestamp"]) == [0, 1, 2, 3, 4]

    def test_rating_always_implicit(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "binarize": False,
                "dataset_path": dataset_path("sequence_wide"),
                "sequential": True,
                "reader": {"header": False}
            }
        }

        df = load_data(config)

        assert (df["rating"] == 1.0).all()

    def test_multi_row_user_session_only(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("multi_row_user"),
                "sequential": True,
                "session_strategy": "session_only",
                "reader": {"header": False}
            }
        }

        df = load_data(config)

        u1 = df[df["userId"] == "1"].sort_values("timestamp")
        assert list(u1["sessionId"]) == [0, 0, 0, 1, 1]

    def test_multi_row_user_flat_flattens_rows_into_one_sequence(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("multi_row_user"),
                "sequential": True,
                "reader": {"header": False}
            }
        }

        df = load_data(config)

        assert "sessionId" not in df.columns
        u1 = df[df["userId"] == "1"].sort_values("timestamp")
        assert list(u1["itemId"]) == ["1", "2", "3", "4", "5"]

    def test_interactions_with_real_timestamp_segments_sessions(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("session_gap"),
                "session_strategy": "session_only",
                "reader": {"header": True}
            }
        }

        loader = get_loader(config)
        df = loader.dataframe

        assert loader.has_real_timestamps is True

        u1 = df[df["userId"] == "1"].sort_values("timestamp")
        assert list(u1["sessionId"]) == [0, 0, 0, 1, 1, 1]

        # User 2 has a single session, which can never be split
        assert "2" not in set(df["userId"])

    def test_interactions_with_real_timestamp_default_to_flat(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("session_gap"),
                "reader": {"header": True}
            }
        }

        loader = get_loader(config)
        df = loader.dataframe

        assert loader.has_real_timestamps is True
        assert "sessionId" not in df.columns

    def test_interactions_without_timestamp_get_no_session_column(self):
        config = {
            "dataset": "dataset_loader",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path("no_timestamp_column"),
                "reader": {"header": True}
            }
        }

        loader = get_loader(config)
        df = loader.dataframe

        assert loader.has_real_timestamps is False
        assert "sessionId" not in df.columns
        assert "timestamp" in df.columns

    def test_fixed_with_real_timestamp_segments_sessions(self):
        config = {
            "dataset": "fixed_strategy_session_gap",
            "data_config": {
                "strategy": "fixed",
                "data_folder": data_folder,
                "session_strategy": "session_only",
                "reader": {"header": True}
            }
        }

        loader = get_loader(config)
        _, train, test = loader.dataframe[0]

        assert loader.has_real_timestamps is True

        u1_train = train[train["userId"] == "1"].sort_values("timestamp")
        assert list(u1_train["sessionId"]) == [0, 0, 0, 1, 1, 1]
        u2_train = train[train["userId"] == "2"]
        assert u2_train["sessionId"].nunique() == 1

        u1_test = test[test["userId"] == "1"]
        assert u1_test["sessionId"].nunique() == 1
        u2_test = test[test["userId"] == "2"].sort_values("timestamp")
        assert list(u2_test["sessionId"]) == [0, 0, 1]

    def test_hierarchy_with_real_timestamp_segments_sessions(self):
        config = {
            "dataset": "hierarchy_strategy_session_gap",
            "data_config": {
                "strategy": "hierarchy",
                "data_folder": data_folder,
                "session_strategy": "session_only",
                "reader": {"header": True}
            }
        }

        folds, train, test = load_data(config)[0]

        assert folds == []
        u1_train = train[train["userId"] == "1"].sort_values("timestamp")
        assert list(u1_train["sessionId"]) == [0, 0, 0, 1, 1, 1]
        u2_test = test[test["userId"] == "2"].sort_values("timestamp")
        assert list(u2_test["sessionId"]) == [0, 0, 1]

    def test_fixed_without_session_only_gets_no_session_column(self):
        config = {
            "dataset": "fixed_strategy_session_gap",
            "data_config": {
                "strategy": "fixed",
                "data_folder": data_folder,
                "reader": {"header": True}
            }
        }

        _, train, test = load_data(config)[0]

        assert "sessionId" not in train.columns
        assert "sessionId" not in test.columns


if __name__ == '__main__':
    pytest.main()
