"""Quick start: Elliot as a library, without a configuration file.

The pipeline `run_experiment` runs, composed by hand: load the data, split it, train an
ItemKNN and test it.

From the root of the repository (the data paths are relative to it):

    python -m examples.quick_start
"""

from elliot.dataset import DataSetLoader, Splitter
from elliot.evaluation import Evaluator
from elliot.hyperoptimization import evaluate, train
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

# Split: the last 20% of each user's interactions go to test
splitter = Splitter(
    data=loader.dataframe,
    splitting_config={"test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2}},
    seed=42,
    has_real_timestamps=loader.has_real_timestamps
)
_, main_data = loader.build(splitter.process_splitting())
dataset = main_data[0]

# Training: hyperparameters as a dict, validated as in a configuration file; the fold is
# evaluated with the default protocol (full ranking, items already seen excluded)
evaluator = Evaluator(metrics=["nDCG", "Recall", "Precision"], cutoffs=[10])

outcome = train(
    model_class=ItemKNN, 
    model_config={"neighborhood": 50, "similarity": "cosine"}, 
    fold=dataset, 
    evaluator=evaluator
)

# Test: the metrics of the trained model on the fold
report = evaluate(
    model=outcome.model,
    fold=dataset,
    evaluator=evaluator
)

for metric, value in report["test_results"][10].items():
    print(f"{metric}@10: {value:.4f}")
