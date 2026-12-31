from itertools import product

from elliot.dataset import Splitter
from elliot.utils.enums import DataLoadingStrategy
from elliot.utils.folder import parent_dir


test_path = parent_dir(__file__)


def generate_param_combinations(key_list, values, base=None):
    if base is None:
        base_list = [{}] * len(key_list)
    elif not isinstance(base, list):
        base_list = [base] * len(key_list)
    else:
        base_list = base
    result = []
    for keys, base in zip(key_list, base_list):
        if not isinstance(keys, tuple):
            keys = (keys,)
        value_lists = [values[k] for k in keys]
        for combo in product(*value_lists):
            overrides = dict(zip(keys, combo))
            config = {**base, **overrides}
            result.append(config)
    return result


def build_folds(loader, config):
    """The folds of an experiment, as `run_experiment` builds them: a single dataset
    split by a `Splitter`, the splits read from disk as they are."""
    splits = None
    if config.data_config.strategy == DataLoadingStrategy.DATASET:
        splits = Splitter(
            loader.dataframe,
            config.splitting,
            seed=config.random_seed,
            has_real_timestamps=loader.has_real_timestamps
        ).process_splitting()
    return loader.build(splits)
