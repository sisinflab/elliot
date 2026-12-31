"""Advanced example: a whole experiment with Elliot as a library, without a configuration file.

MovieLens 1M, pre-filtered, with the attributes of its items, split into train,
validation and test (the splits saved to disk); every model is evaluated among 99
sampled negatives. Four models: a popularity baseline, ItemKNN (grid search), a KNN on
the item attributes (side information) and BPR-MF (TPE search with early stopping, its
weights saved). The best configuration of each one is tested, its recommendations
written, and the results of every model (and of every configuration tried) saved by a
ResultHandler.

From the root of the repository (the data paths are relative to it):

    python -m examples.advanced
"""

from elliot.dataset import DataSetLoader, Splitter
from elliot.evaluation import Evaluator, EvalProtocol
from elliot.hyperoptimization import evaluate, tune
from elliot.recommender import AttributeItemKNN, BPRMFBatch, ItemKNN, MostPop
from elliot.result_handler import ResultHandler
from elliot.utils import logging

# Logging to the terminal and to log/ (as `run_experiment` does); `verbose=False`
# shows only warnings and errors in the terminal, without progress bars
logging.init(verbose=True)

DATA = "data/movielens_1m"
RESULTS = "results/advanced"
# Where the models write: recommendations, weights and performance
OUTPUT = {
    "recs": f"{RESULTS}/recs", 
    "weights": f"{RESULTS}/weights", 
    "performance": f"{RESULTS}/performance"
}


# Data: the interactions, and the attributes of the items as side information (a file
# with one item per line followed by its attribute ids). Pre-filtering keeps the ratings
# of at least 4 stars, then the users and items with at least 10 of them
loader = DataSetLoader(
    data_config={
        "strategy": "dataset",
        "dataset_path": f"{DATA}/dataset.tsv",
        "side_information": [{"dataloader": "ItemAttributes", "attribute_file": f"{DATA}/map.tsv"}]
    },
    prefiltering_config=[
        {"strategy": "global_threshold", "threshold": 4},
        {"strategy": "iterative_k_core", "core": 10}
    ]
)

# Split: the last 20% of each user's interactions go to test, the last 10% of the rest to
# validation; the splits are written to disk, to be read again with `strategy: fixed`
splitter = Splitter(
    data=loader.dataframe,
    splitting_config={
        "test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2},
        "validation_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.1},
        "save_on_disk": True,
        "save_folder": f"{DATA}/splitting"
    },
    seed=42,
    has_real_timestamps=loader.has_real_timestamps
)
val_data, main_data = loader.build(splitter.process_splitting())
val_folds, test_fold = val_data[0], main_data[0]

# Evaluation protocol of every fold: the eval items of each user ranked among 99 sampled
# negatives (sampled once per fold, so that every model is scored on the same ones)
protocol = {"negative_sampling": {"strategy": "random", "num_negatives": 99}}
for fold in [*val_folds, test_fold]:
    fold.protocol = EvalProtocol(dataset=fold, protocol_config=protocol, seed=42)

# One evaluator for every model: the first metric at the first cutoff (nDCG@10) selects
# the configurations
evaluator = Evaluator(
    metrics=["nDCG", "HR", "Precision", "Recall", "ItemCoverage"], 
    cutoffs=[10, 20]
)

# Models and their search spaces, as in a configuration file: lists are choices,
# [distribution, ...] hyperopt distributions; `meta` sets the search and what is saved
models = {
    MostPop: {},
    ItemKNN: {
        "neighborhood": [50, 100, 200],
        "similarity": ["cosine", "jaccard"],
        "meta": {"hyper_opt_alg": "grid", "save_recs": True}
    },
    AttributeItemKNN: {
        "neighborhood": 100,
        "similarity": "cosine",
        "weighting": ["tfidf", "bm25"],
        "meta": {"hyper_opt_alg": "grid"}
    },
    BPRMFBatch: {
        "epochs": 30,
        "batch_size": 2048,
        "factors": [32, 64],
        "lr": ["loguniform", -9, -4],
        "early_stopping": {"monitor": "nDCG@10", "patience": 2},
        "meta": {"hyper_opt_alg": "tpe", "hyper_max_evals": 4, "validation_rate": 5, "save_weights": True}
    }
}

# The results of every model, written to the performance folder at the end: test results
# by cutoff, times, best configurations and every trial of the searches
result_handler = ResultHandler(
    output_config=OUTPUT, 
    evaluator=evaluator, 
    results_config={"save_fold_stats": False}
)

for model_class, search_space in models.items():
    name = model_class.__name__
    searched = [field for field, value in search_space.items() if isinstance(value, list)]
    print(f"\n=== {name} ===")

    # Search on the validation folds, the best configuration trained on the test fold
    outcome = tune(
        model_class=model_class,
        search_space=search_space,
        val_folds=val_folds,
        test_fold=test_fold,
        evaluator=evaluator,
        output_config=OUTPUT
    )
    
    for trial in outcome.all_trial_results:
        print(
            f"{({field: trial['params'][field] for field in searched})}  "
            f"val nDCG@10: {trial['val_metric']:.4f}"
        )

    # Test of the best configuration (its variants too, if any), its recommendations
    # written if it saves them (`meta.save_recs`)
    report = evaluate(
        model=outcome.model,
        fold=test_fold,
        evaluator=evaluator,
        output_config=OUTPUT
    )
    
    result_handler.add_outcome(name, outcome, report)
    
    print(f"Best: {({field: outcome.best_params[field] for field in searched})}  "
          f"test nDCG@10: {report['test_results'][10]['nDCG']:.4f}")

result_handler.save_outputs()
