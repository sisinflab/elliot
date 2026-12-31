"""
Simple results and trials storage for experiments.
"""

import json
import numpy as np
from enum import Enum
from typing import Optional, Union, TYPE_CHECKING

from elliot.evaluation.statistical_significance import PairedTTest, WilcoxonTest
from elliot.namespace import OutputConfig, ResultsConfig, as_config, split_metric
from elliot.result_handler.result_utils import attach_test_fold_stats
from elliot.utils import logging
from elliot.utils.enums import StatTest
from elliot.utils.write import Writer

if TYPE_CHECKING:
    from elliot.evaluation import Evaluator
    from elliot.hyperoptimization import RunOutcome


_EVAL_RESULTS = "test_results"
_EVAL_STD_RESULTS = "test_std_results"
_EVAL_MEAN_RESULTS = "test_mean_results"
_EVAL_STAT_RESULTS = "test_statistical_results"
_EVAL_VARIANT_RESULTS = "test_variant_results"
_EVAL_TIME = "time"

STAT_TESTS = {
    StatTest.PAIRED_TTEST: PairedTTest,
    StatTest.WILCOXON_TEST: WilcoxonTest
}


class ResultHandler:
    """Collects the results of the models of an experiment and writes them to a folder:
    their test results (by cutoff, and of their variants apart), times, best
    configurations, trials, statistics over the test folds and significance tests, as
    the `results` section asks.

    A component like the others: it takes the output folders, the evaluator the results were
    computed with and the `results` section, never the experiment configuration.

    Args:
        output_config (OutputConfig | dict): The folders of an experiment (its
            `output` section): the results are written to `performance`.
        evaluator (Evaluator): The evaluator the results were computed with: its
            significance tests (`paired_ttest`, `wilcoxon_test`), relevance threshold
            and default metric (`default_metric`, of the best models file).
        results_config (ResultsConfig | dict, optional): What to write (the `results` section
            of an experiment). Defaults to its defaults.
    """
    results_config: ResultsConfig

    def __init__(
        self,
        output_config: Union[OutputConfig, dict],
        evaluator: "Evaluator",
        results_config: Optional[Union[ResultsConfig, dict]] = None
    ):
        self.logger = logging.get_logger(self.__class__.__name__)
        self.writer = Writer()

        self.results_config = as_config(ResultsConfig, results_config if results_config is not None else {})
        self.output_folder = as_config(OutputConfig, output_config).performance
        evaluation = evaluator.evaluation_config
        self.paired_ttest = evaluation.paired_ttest
        self.wilcoxon_test = evaluation.wilcoxon_test
        self.rel_threshold = evaluation.relevance_threshold
        self.default_metric = evaluator.default_metric

        self.results = {}  # model_name -> result dict
        self.trials = {}   # model_name -> list[dict]

        # Whether some model ran on several test folds: their best folds differ, so their
        # per-user results cannot be paired by the significance tests
        self._multiple_folds = False

        self._suffix = f"_relthreshold_{self.rel_threshold}"

    def add_outcome(self, model_name: str, outcome: "RunOutcome", report: dict) -> None:
        """Add a model trained and tested on a single test fold: the outcome of its
        training (`train`, `tune`), with its trials, and the report of its test
        (`evaluate(outcome.model, test_fold, ...)`).

        Args:
            model_name (str): Name of the model.
            outcome (RunOutcome): The outcome of its training.
            report (dict): The report of its test.
        """
        trials = [outcome.all_trial_results] if outcome.trials is not None else None
        self.add_model(model_name, [{"loss": None, **outcome.results, **report}], trials)

    def add_model(self, model_name, fold_results, fold_trials=None):
        """Keep, of the test folds of a model, the one of lowest loss (the first if no
        fold has a loss, e.g. restored weights or external recommendations), with its
        trials and, with `save_fold_stats`, the mean and std of the test results over
        the folds.

        Args:
            model_name (str): Name of the configured model.
            fold_results (list): The results of every test fold.
            fold_trials (list, optional): The trials of every test fold (an empty list
                for a fold without hyperparameter search).

        Returns:
            int: The index of the best test fold.
        """
        self._multiple_folds |= len(fold_results) > 1
        losses = [np.inf if result["loss"] is None else result["loss"] for result in fold_results]
        best = int(np.argmin(losses))
        best_eval = fold_results[best]

        if self.results_config.save_fold_stats:
            attach_test_fold_stats(best_eval, fold_results)
        self.add_oneshot_recommender(**best_eval)
        if fold_trials:
            self.add_trials(fold_trials[best], name=model_name)
        return best

    def add_oneshot_recommender(self, **kwargs):
        self.results[kwargs["name"]] = kwargs

    def add_trials(self, obj, name=None):
        results = obj.results if hasattr(obj, "results") else obj
        if not results:
            return
        if name is None:
            name = results[0]["params"]["name"]#.split("_")[0]
        self.trials[name] = results

    def save_outputs(self):
        output = self.output_folder

        if self.results_config.save_performance:
            self.save_results(output=output, triplets=False)
            self.save_variant_results(output=output, triplets=False)
        if self.results_config.save_performance_triplets:
            self.save_results(output=output, triplets=True)
            self.save_variant_results(output=output, triplets=True)

        if self.results_config.save_fold_stats:
            self.save_results(output=output, key="test_mean_results", triplets=False)
            self.save_results(output=output, key="test_std_results", triplets=False)
            if self.results_config.save_fold_stats_triplets:
                self.save_results(output=output, key="test_mean_results", triplets=True)
                self.save_results(output=output, key="test_std_results", triplets=True)

        if self.results_config.save_times:
            self.save_times(output=output)

        if self.results_config.save_best_models:
            metric, cutoff = split_metric(self.default_metric)
            self.save_best_models(output=output, default_metric=metric, default_k=cutoff)

        if self.results_config.save_trials:
            self.save_trials(output=output)

        if self.results_config.save_statistical and (self.paired_ttest or self.wilcoxon_test) \
                and self._multiple_folds:
            self.logger.warning(
                "You are using a splitting strategy with folds. "
                "Paired TTest and Wilcoxon Test are not available!"
            )
        elif self.results_config.save_statistical:
            if self.paired_ttest:
                self.save_statistical_results(StatTest.PAIRED_TTEST, output=output)
            if self.wilcoxon_test:
                self.save_statistical_results(StatTest.WILCOXON_TEST, output=output)

    # def _is_new_recommender(self, params):
    #     if isinstance(params, SimpleNamespace):
    #         return False
    #     if isinstance(params, dict):
    #         return "meta" not in params
    #     return False
    #
    # def _cutoffs(self, items, key):
    #     for entry in items:
    #         if key in entry:
    #             return list(entry[key].keys())
    #     return []

    # def _collect_cutoff(self, items, key, k):
    #     data = {}
    #     for entry in items:
    #         if key in entry and k in entry[key]:
    #             data[entry["params"]["name"]] = entry[key][k]
    #     return data

    # def _write_table(self, data, output, filename):
    #     if not data:
    #         return
    #     info = pd.DataFrame.from_dict(data, orient="index")
    #     info.insert(0, "model", info.index)
    #     info.to_csv(os.path.abspath(os.sep.join([output, filename])), sep="\t", index=False)
    #
    # def _write_triplets(self, data, output, filename):
    #     if not data:
    #         return
    #     info = pd.DataFrame.from_dict(data, orient="index")
    #     info.insert(0, "model", info.index)
    #     triplets = info.set_index("model").stack().reset_index()
    #     triplets.to_csv(
    #         os.path.abspath(os.sep.join([output, filename])),
    #         sep="\t",
    #         index=False,
    #         header=["model", "metric", "value"],
    #     )

    def save_results(self, output="", key=_EVAL_RESULTS, triplets=False):
        results_dict = {
            name: entry.get(key, {})
            for name, entry in self.results.items()
        }

        values = next(iter(results_dict.values()))

        results = {}
        for k in values.keys():
            results[k] = {name: entry[k] for name, entry in results_dict.items()}

        self.writer.write_results(
            results=results,
            save_folder=output,
            file_name=f"_{key}{self._suffix}",
            header=self.results_config.writer.header,
            ext=self.results_config.writer.ext,
            sep=self.results_config.writer.sep,
            triplets=triplets
        )

    def save_variant_results(self, output="", triplets=False):
        """Write the test results of the models that have variants
        (`AbstractRecommender.eval_variants`), apart from those of the models: for every
        such model, a row with its own results and a row per variant, named
        `<model>-<variant>`. Nothing is written if no model has variants.

        Args:
            output (str): The output folder.
            triplets (bool): Whether to write the results as triplets.
        """
        rows = {}
        for name, entry in self.results.items():
            variants = entry.get(_EVAL_VARIANT_RESULTS)
            if not variants:
                continue
            for k, metrics in entry[_EVAL_RESULTS].items():
                rows.setdefault(k, {})[name] = metrics
                for label, results in variants.items():
                    rows[k][f"{name}-{label}"] = results[k]

        if not rows:
            return

        self.writer.write_results(
            results=rows,
            save_folder=output,
            file_name=f"_{_EVAL_VARIANT_RESULTS}{self._suffix}",
            header=self.results_config.writer.header,
            ext=self.results_config.writer.ext,
            sep=self.results_config.writer.sep,
            triplets=triplets
        )

    def save_times(self, output=""):
        data = {
            name: {_EVAL_TIME: entry[_EVAL_TIME]}
            for name, entry in self.results.items() if _EVAL_TIME in entry
        }

        self.writer.write_times(
            data=data,
            save_folder=output,
            file_name=self._suffix,
            header=self.results_config.writer.header,
            ext=self.results_config.writer.ext,
            sep=self.results_config.writer.sep
        )

    def save_trials(self, output=""):
        if not self.trials:
            return

        trials = self._normalize(self.trials)

        if "json" in self.results_config.trials_formats:
            self.writer.write_trials(
                trials=trials,
                save_folder=output,
                file_name=self._suffix,
                frmt="json"
            )

        if "tabular" in self.results_config.trials_formats:
            trials_dict = {}
            for model_name, trials_list in trials.items():
                rows = []
                for idx, entry in enumerate(trials_list):
                    rows.append({
                        "model": model_name,
                        "trial": idx,
                        "loss": entry.get("loss"),
                        "status": entry.get("status"),
                        "val_metric": entry.get("val_metric"),
                        "time": self._to_json(entry.get("time")),
                        "objective": self._to_json(entry.get("objective")),
                        "params": self._to_json(entry.get("params")),
                        "val_results": self._to_json(entry.get("val_results"))
                    })
                    if "val_variant_results" in entry:
                        rows[-1]["val_variant_results"] = self._to_json(entry["val_variant_results"])
                trials_dict[model_name] = rows

            self.writer.write_trials(
                trials=trials_dict,
                save_folder=output,
                file_name=self._suffix,
                frmt="tabular",
                header=self.results_config.writer.header,
                ext=self.results_config.writer.ext,
                sep=self.results_config.writer.sep
            )

    def save_best_models(self, output="../results/", default_metric="nDCG", default_k=10):
        models = [{
            "default_validation_metric": default_metric,
            "default_validation_cutoff": default_k,
            "rel_threshold": self.rel_threshold,
        }]

        results = {name: entry.get("params", {}) for name, entry in self.results.items()}
        results = self._normalize(results)

        for model_name, params in results.items():
            models += [{
                # External recommendations have no meta parameters
                "meta": params.get("meta", {}),
                "recommender": model_name,
                "configuration": {key: value for key, value in params.items() if key != "meta"},
            }]

        self.writer.write_params(
            params=models,
            save_folder=output,
            file_name=self._suffix,
        )

    def save_statistical_results(self, stat_test, output="../results/"):
        results_dict = {
            name: entry.get(_EVAL_STAT_RESULTS, {})
            for name, entry in self.results.items()
        }

        values = next(iter(results_dict.values()))

        results = {}
        for k in values.keys():
            results_list = []
            paired = set()
            for i, left in results_dict.items():
                for j, right in results_dict.items():
                    if i == j or (j, i) in paired:
                        continue
                    paired.add((i, j))
                    metrics = left[k].keys()
                    for metric_name in metrics:
                        array_0 = left[k][metric_name]
                        array_1 = right[k][metric_name]
                        common_users = STAT_TESTS[stat_test].common_users(array_0, array_1)
                        p_value = STAT_TESTS[stat_test].compare(array_0, array_1, common_users)
                        results_list.append((i, j, metric_name, p_value))
                        results_list.append((j, i, metric_name, p_value))
            results[k] = results_list

        self.writer.write_statistical_results(
            results=results,
            save_folder=output,
            file_name=self._suffix,
            header=self.results_config.writer.header,
            ext=self.results_config.writer.ext,
            sep=self.results_config.writer.sep,
            stat_test=stat_test.value
        )

    # Backward-compatible wrappers
    def save_best_results(self, output=""):
        self.save_results(output=output, key=_EVAL_RESULTS, triplets=False)

    def save_best_results_std(self, output=""):
        self.save_results(output=output, key=_EVAL_STD_RESULTS, triplets=False)

    def save_best_results_mean(self, output=""):
        self.save_results(output=output, key=_EVAL_MEAN_RESULTS, triplets=False)

    def save_best_results_as_triplets(self, output="../results/"):
        self.save_results(output=output, key=_EVAL_RESULTS, triplets=True)

    def save_best_results_std_as_triplets(self, output="../results/"):
        self.save_results(output=output, key=_EVAL_STD_RESULTS, triplets=True)

    def _normalize(self, value):
        # if isinstance(value, SimpleNamespace):
        #     return {k: self._normalize(v) for k, v in vars(value).items()}
        if isinstance(value, dict):
            return {k: self._normalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._normalize(v) for v in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Enum):
            return value.value
        return value

    def _to_json(self, value):
        if value is None:
            return None
        return json.dumps(self._normalize(value), ensure_ascii=True)
