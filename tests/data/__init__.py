from elliot.utils.folder import path_joiner
from tests import test_path, generate_param_combinations


data_folder = path_joiner(test_path, "data", "{0}")
dataset_path = lambda file_name=None: path_joiner(data_folder, f"{file_name or "dataset"}.tsv")


# DataSetLoader

params_dataset_loader_fail = {
    "invalid_fixed": generate_param_combinations(
        [("data_folder", "sequential")],
        {
            "data_folder": ["non/existent/path", 3, None],
            "sequential": [False, "invalid"]
        }
    ),
    "invalid_dataset": generate_param_combinations(
        [("dataset_path", "sequential")],
        {
            "dataset_path": ["non/existent/path", [3], None],
            "sequential": [False, "invalid"]
        }
    ),
    "invalid_strategy": generate_param_combinations(
        [("strategy", "sequential")],
        {
            "strategy": ["invalid", 3, None],
            "sequential": [False, "invalid"]
        }
    )
}


# PreFilter

params_pre_filtering_fail = {
    "invalid_global_threshold": generate_param_combinations(
        ["threshold"],
        {"threshold": [-3, "invalid"]}
    ),
    "invalid_user_k_core": generate_param_combinations(
        ["core"],
        {"core": [-5, [3]]}
    ),
    "invalid_item_k_core": generate_param_combinations(
        ["core"],
        {"core": [-5, 2.5]}
    ),
    "invalid_iterative_k_core": generate_param_combinations(
        ["core"],
        {"core": [-5, "invalid"]}
    ),
    "invalid_n_rounds_k_core": generate_param_combinations(
        ["core", "rounds"],
        {
            "core": [-5, [3]],
            "rounds": [-5, [3]]
        },
        base={"core": 2, "rounds": 2}
    ),
    "invalid_cold_users": generate_param_combinations(
        ["threshold"],
        {"threshold": [-5, "invalid", None]}
    ),
    "invalid_strategy": generate_param_combinations(
        ["strategy"],
        {"strategy": ["invalid", 3, None]}
    )
}


# Splitter

params_splitting_fail = {
    "invalid_holdout_test_ratio": generate_param_combinations(
        [("strategy", "test_ratio")],
        {
            "strategy": ["temporal_holdout", "random_holdout"],
            "test_ratio": [0.0, 2.5, [3], None]
        }
    ),
    "invalid_holdout_leave_n_out": generate_param_combinations(
        [("strategy", "leave_n_out")],
        {
            "strategy": ["temporal_holdout", "random_holdout"],
            "leave_n_out": [300, -3, "invalid", None]
        }
    ),
    "invalid_random_subsampling_test_ratio": generate_param_combinations(
        ["folds", "test_ratio"],
        {
            "folds": [31, [3], None],
            "test_ratio": [1.0, "invalid", None]
        },
        base={"strategy": "random_subsampling", "folds": 3, "test_ratio": 0.1}
    ),
    "invalid_random_subsampling_leave_n_out": generate_param_combinations(
        ["folds", "leave_n_out"],
        {
            "folds": [31, "invalid", None],
            "leave_n_out": [200, 2.5, None]
        },
        base={"strategy": "random_subsampling", "folds": 3, "leave_n_out": 2}
    ),
    "invalid_random_cross_validation": generate_param_combinations(
        ["folds"],
        {"folds": [31, 2.5]},
        base={"strategy": "random_cross_validation"}
    ),
    "invalid_fixed_timestamp": generate_param_combinations(
        ["timestamp", "test_ratio"],
        {
            "timestamp": [50, [3]],
            "test_ratio": [1.0, "invalid"]
        },
        base={"strategy": "fixed_timestamp"}
    ),
    "invalid_best_timestamp": generate_param_combinations(
        ["min_below", "min_over"],
        {
            "min_below": [100, "invalid"],
            "min_over": [100, "invalid"]
        },
        base={"strategy": "fixed_timestamp", "min_below": 1, "min_over": 1}
    ),
    "invalid_strategy": generate_param_combinations(
        ["strategy"],
        {"strategy": ["invalid", 3, None]},
        base={"test_ratio": 0.1}
    )
}
