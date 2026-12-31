import pytest

from elliot.dataset import DataSetLoader, Splitter
from elliot.evaluation import Evaluator, EvalProtocol
from elliot.namespace import ExternalRecsConfig
from elliot.recommender.external import RecommendationFile
from elliot.utils.folder import path_joiner

from tests.recommender import params_external_recs_fail as p, external_dataset_path


# Every user's last interaction is its test item: u1 -> i3, u2 -> i4, u3 -> i5, u4 -> i2
_test_items = {"u1": "i3", "u2": "i4", "u3": "i5", "u4": "i2"}
# A training item of every user, ranked above its test item
_seen_items = {"u1": "i1", "u2": "i1", "u3": "i2", "u4": "i1"}


def get_dataset(protocol=None):
    loader = DataSetLoader({"strategy": "dataset", "dataset_path": external_dataset_path, "reader": {"header": True}})
    splits = Splitter(loader.dataframe, {"test_splitting": {"strategy": "temporal_holdout", "leave_n_out": 1}})
    _, main_data = loader.build(splits.process_splitting())
    dataset = main_data[0]
    dataset.protocol = EvalProtocol(dataset, protocol_config=protocol)
    return dataset


def write_recs(folder, rows, name="recs"):
    path = path_joiner(folder, f"{name}.tsv")
    with open(path, "w") as file:
        file.writelines("\t".join(str(value) for value in row) + "\n" for row in rows)
    return path


def hit_rate(recs, dataset, k=1):
    evaluator = Evaluator(metrics=["HR"], cutoffs=[k])
    _, results = evaluator.score(recs, dataset, batch_size=2)
    return results[k]["test_results"]["HR"]


class TestRecommendationFile:

    def test_scores(self, tmp_path):
        dataset = get_dataset()
        rows = [(u, i, 0.9) for u, i in _test_items.items()] + [(u, "i5" if i != "i5" else "i4", 0.5)
                                                                 for u, i in _test_items.items()]

        recs = RecommendationFile(write_recs(tmp_path, rows), dataset, "recs")

        assert hit_rate(recs, dataset) == 1

    @pytest.mark.parametrize("test_first,expected", [(True, 1), (False, 0)])
    def test_file_order_without_scores(self, tmp_path, test_first, expected):
        dataset = get_dataset()
        others = {"u1": "i4", "u2": "i5", "u3": "i3", "u4": "i3"}
        rows = []
        for user, item in _test_items.items():
            pair = [(user, item), (user, others[user])]
            rows += pair if test_first else pair[::-1]

        recs = RecommendationFile(write_recs(tmp_path, rows), dataset, "recs")

        assert hit_rate(recs, dataset) == expected

    def test_private_ids(self, tmp_path):
        dataset = get_dataset()
        users, items = dataset.get_mappings()
        rows = [(users[u], items[i], 1.0) for u, i in _test_items.items()]

        recs = RecommendationFile(write_recs(tmp_path, rows), dataset, "recs", id_space="private")

        assert hit_rate(recs, dataset) == 1

    def test_unlisted_items_never_ranked(self, tmp_path):
        dataset = get_dataset()

        recs = RecommendationFile(write_recs(tmp_path, [("u1", "i3", 1.0)]), dataset, "recs")
        collected_k = 3

        assert hit_rate(recs, dataset, k=collected_k) == 0.25

    def test_best_score_of_duplicates(self, tmp_path):
        dataset = get_dataset()
        rows = [("u1", "i3", 0.1), ("u1", "i4", 0.5), ("u1", "i3", 0.9)]

        recs = RecommendationFile(write_recs(tmp_path, rows), dataset, "recs")

        assert hit_rate(recs, dataset) == 0.25

    def test_unknown_rows_dropped(self, tmp_path):
        dataset = get_dataset()
        rows = [(u, i, 0.9) for u, i in _test_items.items()]
        # Users and items not in the training set, and rows without a valid score
        unknown = [("u9", "i3", 1.0), ("u1", "i9", 1.0), ("u2", "i5", "none")]

        recs = RecommendationFile(write_recs(tmp_path, rows + unknown), dataset, "recs")

        assert recs._listed.nnz == len(rows)
        assert hit_rate(recs, dataset) == 1

    def test_seen_items_masked(self, tmp_path):
        dataset = get_dataset()
        rows = [(u, _seen_items[u], 1.0) for u in _test_items] + [(u, i, 0.5) for u, i in _test_items.items()]

        recs = RecommendationFile(write_recs(tmp_path, rows), dataset, "recs")

        assert hit_rate(recs, dataset) == 1

    def test_negative_sampling(self, tmp_path):
        dataset = get_dataset({"negative_sampling": {"strategy": "random", "num_negatives": 1}})
        rows = [(u, i, 0.9) for u, i in _test_items.items()]

        recs = RecommendationFile(write_recs(tmp_path, rows), dataset, "recs")

        assert hit_rate(recs, dataset) == 1


class TestRecommendationFileFailures:

    @pytest.mark.parametrize("params", p["invalid_file"])
    def test_invalid_file(self, tmp_path, params):
        path = path_joiner(tmp_path, "recs.tsv")
        with open(path, "w") as file:
            file.write(params["content"])

        with pytest.raises(ValueError):
            RecommendationFile(path, get_dataset(), "recs")

    @pytest.mark.parametrize("params", p["invalid_id_space"])
    def test_invalid_id_space(self, tmp_path, params):
        path = write_recs(tmp_path, [("u1", "i3", 1.0)])

        with pytest.raises(ValueError):
            RecommendationFile(path, get_dataset(), "recs", id_space=params["id_space"])


class TestFromConfig:

    def test_file(self, tmp_path):
        dataset = get_dataset()
        path = write_recs(tmp_path, [(u, i, 1.0) for u, i in _test_items.items()])

        (named,), (unnamed,) = (
            RecommendationFile.from_config(ExternalRecsConfig(path=path, name=name), dataset)
            for name in ("perfect", None)
        )

        assert named.name == "perfect"
        assert unnamed.name == "recs"
        assert (named.path, named.id_space) == (path, "public")
        assert hit_rate(named, dataset) == 1

    def test_folder(self, tmp_path):
        dataset = get_dataset()
        write_recs(tmp_path, [(u, i, 1.0) for u, i in _test_items.items()], name="perfect")
        write_recs(tmp_path, [(u, _seen_items[u], 1.0) for u in _test_items], name="seen")

        recs = RecommendationFile.from_config({"folder": str(tmp_path)}, dataset)

        results = {r.name: hit_rate(r, dataset) for r in recs}
        # Seen items are masked: nothing is left to recommend
        assert results == {"perfect": 1, "seen": 0}

    def test_header(self, tmp_path):
        dataset = get_dataset()
        rows = [("user", "item", "score")] + [(u, i, 1.0) for u, i in _test_items.items()]
        entry = ExternalRecsConfig(
            path=write_recs(tmp_path, rows),
            reader={"header": True, "columns": {"user_id_col": "user", "item_id_col": "item", "rating_col": "score"}}
        )

        (recs,) = RecommendationFile.from_config(entry, dataset)

        assert hit_rate(recs, dataset) == 1


class TestFromConfigFailures:

    def test_empty_folder(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            RecommendationFile.from_config(ExternalRecsConfig(folder=str(tmp_path)), get_dataset())


if __name__ == "__main__":
    pytest.main()
