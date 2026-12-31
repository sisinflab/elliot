"""Quick start: a hyperparameter search with Elliot as a library, without a configuration file.

The data are split into train, validation and test: every configuration of ItemKNN is
trained on the validation fold and scored on its validation items, the best one is
trained again on the whole training set of the test fold and tested.

From the root of the repository (the data paths are relative to it):

    python -m examples.quick_start_hyperopt
"""

from elliot.dataset import DataSetLoader, Splitter
from elliot.evaluation import Evaluator
from elliot.hyperoptimization import evaluate, tune
from elliot.recommender import ItemKNN
from elliot.utils import logging

# Logging to the terminal and to log/ (as `run_experiment` does); `verbose=False`
# shows only warnings and errors in the terminal, without progress bars
logging.init(verbose=True)


# Data: (userId, itemId, rating, timestamp) rows, tab-separated, without a header
loader = DataSetLoader(
    data_config={
        "strategy": "dataset",
        "dataset_path": "data/movielens_100k/dataset.tsv"
    }
)

# Split: the last 20% of each user's interactions go to test, 
# the last 20% of the rest to validation
splitter = Splitter(
    data=loader.dataframe,
    splitting_config={
        "test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2},
        "validation_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2}
    },
    seed=42,
    has_real_timestamps=loader.has_real_timestamps
)
val_data, main_data = loader.build(splitter.process_splitting())
# The validation folds of the first test fold, and the test fold
val_folds, test_fold = val_data[0], main_data[0]

# Search space, as in a configuration file: lists are choices, searched exhaustively by
# the grid (e.g. "neighborhood": ["quniform", 10, 200, 10] with "tpe" and "hyper_max_evals")
search_space = {
    "neighborhood": [20, 50, 100],
    "similarity": ["cosine", "jaccard"],
    "meta": {"hyper_opt_alg": "grid", "validation_metric": "nDCG@10"}
}

# Search on the validation folds, then the best configuration trained on the test fold
evaluator = Evaluator(metrics=["nDCG", "Recall", "Precision"], cutoffs=[10])

outcome = tune(
    model_class=ItemKNN, 
    search_space=search_space, 
    val_folds=val_folds, 
    test_fold=test_fold, 
    evaluator=evaluator
)

for trial in outcome.all_trial_results:
    print(
        f"{trial['params']['neighborhood']:>4} "
        f"{trial['params']['similarity']:<8} " 
        f"nDCG@10: {trial['val_metric']:.4f}"
    )

print(f"Best: {outcome.best_params['neighborhood']} {outcome.best_params['similarity']}")

# Test: the metrics of the best model on the test fold
report = evaluate(
    model=outcome.model,
    fold=test_fold,
    evaluator=evaluator
)

for metric, value in report["test_results"][10].items():
    print(f"{metric}@10: {value:.4f}")
