import pytest
import pandas as pd
from types import SimpleNamespace

from elliot.namespace import ResultsConfig
from elliot.result_handler import ResultHandler
from elliot.result_handler.result_utils import aggregate_val_folds_results


def get_handler(output, **results):
    config = SimpleNamespace(
        results=ResultsConfig(**results),
        path_output_rec_performance=str(output),
        evaluation=SimpleNamespace(paired_ttest=False, wilcoxon_test=False, relevance_threshold=0)
    )
    return ResultHandler(config)


def entry(name, value, variants=None):
    out = {"name": name, "test_results": {10: {"nDCG": value}}}
    if variants is not None:
        out["test_variant_results"] = {label: {10: {"nDCG": v}} for label, v in variants.items()}
    return out


def fold(value, variants=None):
    out = {"name": "AMF", "params": {}, "val_results": {10: {"nDCG": value}},
           "val_statistical_results": {}, "time": 1.0}
    if variants is not None:
        out["val_variant_results"] = {label: {10: {"nDCG": v}} for label, v in variants.items()}
    return out


class TestResultHandler:

    def test_variant_results(self, tmp_path):
        handler = get_handler(tmp_path)
        handler.add_oneshot_recommender(**entry("AMF", 0.3, {"SSAP": 0.2, "MSAP": 0.1}))
        handler.add_oneshot_recommender(**entry("ItemKNN", 0.4))

        handler.save_variant_results(output=str(tmp_path))

        # Only the models with variants: their own row, then one per variant
        files = list(tmp_path.glob("rec_cutoff_10_test_variant_results*"))
        assert len(files) == 1
        table = pd.read_csv(files[0], sep="\t")
        assert table["model"].tolist() == ["AMF", "AMF-SSAP", "AMF-MSAP"]
        assert table["nDCG"].tolist() == pytest.approx([0.3, 0.2, 0.1])

    def test_variant_results_triplets(self, tmp_path):
        handler = get_handler(tmp_path)
        handler.add_oneshot_recommender(**entry("AMF", 0.3, {"SSAP": 0.2}))

        handler.save_variant_results(output=str(tmp_path), triplets=True)

        files = list(tmp_path.glob("triplets_rec_cutoff_10_test_variant_results*"))
        assert len(files) == 1

    def test_no_variants_no_file(self, tmp_path):
        handler = get_handler(tmp_path)
        handler.add_oneshot_recommender(**entry("ItemKNN", 0.4))

        handler.save_variant_results(output=str(tmp_path))

        assert not list(tmp_path.iterdir())

    def test_save_outputs_writes_variants_apart(self, tmp_path):
        handler = get_handler(
            tmp_path, save_times=False, save_best_models=False, save_trials=False, save_fold_stats=False
        )
        handler.add_oneshot_recommender(**entry("AMF", 0.3, {"SSAP": 0.2}))

        handler.save_outputs()

        # The results of the models stay in their own file, without the variants
        main = [f for f in tmp_path.glob("rec_cutoff_10_test_results*")]
        assert len(main) == 1
        assert pd.read_csv(main[0], sep="\t")["model"].tolist() == ["AMF"]
        assert len(list(tmp_path.glob("rec_cutoff_10_test_variant_results*"))) == 1


class TestAggregateValFoldsResults:

    def test_variants_averaged(self):
        result = aggregate_val_folds_results([fold(0.2, {"SSAP": 0.1}), fold(0.4, {"SSAP": 0.3})])

        assert result["val_results"][10]["nDCG"] == pytest.approx(0.3)
        assert result["val_variant_results"]["SSAP"][10]["nDCG"] == pytest.approx(0.2)

    def test_no_variants(self):
        result = aggregate_val_folds_results([fold(0.2), fold(0.4)])

        assert "val_variant_results" not in result


if __name__ == "__main__":
    pytest.main()
