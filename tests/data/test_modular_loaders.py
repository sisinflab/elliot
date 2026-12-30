import pytest
import numpy as np

from elliot.dataset import DataSetLoader
from elliot.namespace import build_namespace
from elliot.utils.enums import Materialization
from elliot.utils.folder import path_joiner

from tests.data import data_folder, dataset_path

current_path = path_joiner(__file__)


def get_loader(side_information, dataset_file=None, models=None):
    config_data = {
        "experiment": {
            "dataset": "modular_loaders",
            "data_config": {
                "strategy": "dataset",
                "dataset_path": dataset_path(dataset_file),
                "reader": {"header": True},
                "side_information": side_information,
            },
            "splitting": {
                "test_splitting": {
                    "strategy": "random_subsampling",
                    "test_ratio": 0.2
                }
            },
            "models": models or {}
        }
    }
    config = build_namespace(config_path=current_path, config_data=config_data)
    return DataSetLoader(config=config)

def load_data(side_information, before_first_load=None):
    name = side_information["dataloader"]
    loader = get_loader(side_information)
    _, main_data = loader.build()
    fold = main_data[0]

    if before_first_load is not None:
        before_first_load(fold.side_info.get_loader(name))

    return fold.side_info.get(name), fold, loader


class TestItemAttributes:
    data_path = path_joiner(data_folder, "item_attributes")

    def test_returns_item_features_aligned_to_the_train_fold(self):
        config = {
            "dataloader": "ItemAttributes",
            "attribute_file": path_joiner(self.data_path, "attributes.tsv"),
        }

        payloads, fold, _ = load_data(config)

        payload = payloads["item_features"]
        assert payload.shape[0] == fold.train_set.dims[1]
        assert len(payload.col_ids) > 0
        assert payload.to_dense().sum() > 0

    def test_load_narrows_items_to_attribute_file_coverage(self):
        config = {
            "dataloader": "ItemAttributes",
            "attribute_file": path_joiner(self.data_path, "attrs.tsv"),
        }

        loader = get_loader(config)

        assert loader.side_information["ItemAttributes"].get_mapped()[1] == {"1"}

    def test_reads_features_as_string_tokens(self):
        config = {
            "dataloader": "ItemAttributes",
            "attribute_file": path_joiner(self.data_path, "named_attributes.tsv"),
        }

        attributes = get_loader(config).side_information["ItemAttributes"]
        payload = attributes.load()["item_features"]
        dense = payload.to_dense()

        # Names work as features as they are: "\r" stripped, empty tokens and
        # duplicates dropped, one column per distinct token
        assert attributes.get_mapped()[1] == {"1", "2", "3"}
        assert payload.col_ids == ["decade:1980s", "decade:1990s", "genre:Animation", "genre:Comedy"]
        rows = {
            item: {payload.col_ids[c] for c in dense[payload.id_map[item]].nonzero()[0]}
            for item in ("1", "2", "3")
        }
        assert rows == {
            "1": {"genre:Animation", "genre:Comedy", "decade:1990s"},
            "2": {"genre:Comedy", "decade:1990s"},
            "3": {"decade:1980s"},
        }


    def test_released_after_its_last_model(self):
        config = {
            "dataloader": "ItemAttributes",
            "attribute_file": path_joiner(self.data_path, "attributes.tsv"),
        }
        loader = get_loader(config, models={"ItemKNN": {}, "AttributeItemKNN": {}, "VSM": {}})
        _, main_data = loader.build()
        main_data[0].side_info.get("ItemAttributes")
        payloads = loader.side_information._payloads

        # Kept while a model declaring it still has to run
        loader.release_side_information("ItemKNN")
        loader.release_side_information("AttributeItemKNN")
        assert payloads["ItemAttributes"] is not None

        loader.release_side_information("VSM")
        assert payloads["ItemAttributes"] is None


class TestPairwiseLoaders:
    data_path = path_joiner(data_folder, "pairwise")

    @pytest.mark.parametrize("name,key_name,field_name,file_name,dim", [
        ("ItemItem", "item_similarity", "interactions_ii", "item_item.json", 1),
        ("UserUser", "user_similarity", "interactions_uu", "user_user.json", 0),
    ])
    def test_returns_square_sparse_payload_aligned_to_the_train_fold(
        self, name, key_name, field_name, file_name, dim
    ):
        config = {
            "dataloader": name,
            field_name: path_joiner(self.data_path, file_name),
        }

        payloads, fold, _ = load_data(config)

        payload = payloads[key_name]
        assert payload.shape[0] == payload.shape[1] == fold.train_set.dims[dim]
        assert payload.sparse.nnz > 0

    @pytest.mark.parametrize("name,key_name,field_name", [
        ("ItemItem", "item_similarity", "interactions_ii"),
        ("UserUser", "user_similarity", "interactions_uu"),
    ])
    def test_load_supports_weighted_pair_key_layout(self, name, key_name, field_name):
        config = {
            "dataloader": name,
            field_name: path_joiner(self.data_path, "sentiment.json"),
        }
        
        loader = get_loader(config)
        payload = loader.side_information[name].load()[key_name]
        dense = payload.to_dense()

        a, b, c = ("1", "2", "3")
        assert dense[payload.id_map[a], payload.id_map[b]] == pytest.approx(0.75)
        assert dense[payload.id_map[b], payload.id_map[c]] == pytest.approx(0.5)


class TestChainedKG:
    data_path = path_joiner(data_folder, "chained_kg")

    def test_load_via_shared_feature_map_adapter(self):
        config = {
            "dataloader": "ChainedKG",
            "map": path_joiner(self.data_path, "map.tsv"),
            "features": path_joiner(self.data_path, "features.tsv"),
            "properties": path_joiner(self.data_path, "properties.txt"),
            "additive": True,
            "threshold": 0,
        }

        payloads, fold, _ = load_data(config)

        chainedkg = fold.side_info.get_loader("ChainedKG")
        assert chainedkg.alignment is not None
        assert chainedkg.get_mapped()[1]  # non-empty, real item domain

        payload = payloads["item_features"]
        assert payload.shape[0] == fold.train_set.dims[1]
        assert len(payload.col_ids) > 0

        # Second request returns the exact same cached dict (no reload) -- the general
        # caching contract itself is covered end-to-end in
        # `TestFoldSideInfoPrivateView`.
        assert fold.side_info.get("ChainedKG") is payloads


class TestKGPathFeatures:
    data_path = path_joiner(data_folder, "kgflex")

    def test_load_combines_first_and_second_order_features(self):
        config = {
            "dataloader": "KGPathFeatures",
            "mapping": path_joiner(self.data_path, "mapping.tsv"),
            "kg_train": path_joiner(self.data_path, "train.tsv"),
            "second_hop": path_joiner(self.data_path, "second_hop.tsv"),
            "additive": True,
            "threshold": 0,
        }

        payloads, fold, _ = load_data(config)

        payload = payloads["item_features"]
        assert payload.shape[0] == fold.train_set.dims[1]
        assert len(payload.col_ids) > 0


class TestKGTriples:
    data_path = path_joiner(data_folder, "kg_triples")

    # CASE 1: kg_train holds raw KG ids directly (here plain "fN" strings) -
    # item_mapping bridges an item straight to that raw id, no entity_mapping needed
    def test_item_mapping_bridges_items_to_raw_kg_ids(self):
        config = {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(self.data_path, "kg_train_direct.txt"),
            "item_mapping": path_joiner(self.data_path, "item_mapping.tsv"),
        }

        loader = get_loader(config)
        kg_completion = loader.side_information["KGTriples"]
        payload = kg_completion.load()["kg_triples"]

        assert len(payload.heads) > 100
        assert payload.item_entity_map
        assert set(payload.item_entity_map.keys()) <= kg_completion.items

    def test_id2entity_is_still_valued_by_the_raw_kg_id(self):
        config = {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(self.data_path, "kg_train_direct.txt"),
            "item_mapping": path_joiner(self.data_path, "item_mapping.tsv"),
        }

        loader = get_loader(config)
        payload = loader.side_information["KGTriples"].load()["kg_triples"]

        assert all(str(raw_id).startswith("f") for raw_id in payload.id2entity.values())
        assert all(str(raw_id).startswith("rel") for raw_id in payload.id2relation.values())

    # CASE 1b: no item_mapping at all - kg_train already uses the interactions
    # file's own item ids directly (e.g. KGAT-style dumps), so the loader falls
    # back to an identity bridge (domain id -> domain id)
    def test_no_item_mapping_falls_back_to_identity_bridge(self):
        config = {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(self.data_path, "kg_train_item_ids_match_dataset.txt"),
        }

        loader = get_loader(config)
        kg_completion = loader.side_information["KGTriples"]
        payload = kg_completion.load()["kg_triples"]

        assert len(payload.heads) == 20
        assert payload.item_entity_map
        assert set(payload.item_entity_map.keys()) == {str(i) for i in range(1, 11)}
        assert set(payload.item_entity_map.keys()) == kg_completion.items

    # CASE 2: kg_train already holds ids remapped away from freebase
    # (`kg_train_remapped.tsv`) - item_mapping (item -> freebase id) is composed
    # through entity_mapping (freebase id -> kg_train's own id) to reach kg_train's
    # actual entities
    def test_item_mapping_composed_through_entity_mapping(self):
        config = {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(self.data_path, "kg_train_remapped.tsv"),
            "item_mapping": path_joiner(self.data_path, "item_mapping.tsv"),
            "entity_mapping": path_joiner(self.data_path, "entity_mapping.tsv"),
        }

        payloads, _, loader = load_data(config)
        kgin = loader.side_information["KGTriples"]

        payload = payloads["kg_triples"]
        assert len(payload.heads) > 100
        assert set(payload.item_entity_map.keys()) == set(range(len(kgin.items)))
        assert len(kgin.items) > 40

    def test_id2entity_and_id2relation_resolve_to_the_freebase_id(self):
        config = {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(self.data_path, "kg_train_remapped.tsv"),
            "item_mapping": path_joiner(self.data_path, "item_mapping.tsv"),
            "entity_mapping": path_joiner(self.data_path, "entity_mapping.tsv"),
            "relation_mapping": path_joiner(self.data_path, "relation_mapping.tsv"),
        }

        payloads, _, _ = load_data(config)
        payload = payloads["kg_triples"]

        assert len(payload.id2entity) == 77
        assert all(str(raw_id).startswith("f") for raw_id in payload.id2entity.values())
        assert len(payload.id2relation) == 5
        assert all(str(raw_id).startswith("rf") for raw_id in payload.id2relation.values())

    def test_built_index_assigns_item_entities_first(self):
        config = {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(self.data_path, "kg_train_remapped.tsv"),
            "item_mapping": path_joiner(self.data_path, "item_mapping.tsv"),
            "entity_mapping": path_joiner(self.data_path, "entity_mapping.tsv"),
        }

        payloads, _, _ = load_data(config)
        payload = payloads["kg_triples"]

        item_ids = set(payload.item_entity_map.values())
        other_ids = set(payload.id2entity.keys()) - item_ids

        # Items get the lowest ids, as a contiguous 0..n_items-1 block
        assert item_ids == set(range(len(item_ids)))
        assert other_ids and max(item_ids) < min(other_ids)

    def test_defaults_to_memory_materialization(self):
        config = {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(self.data_path, "kg_train_remapped.tsv"),
            "item_mapping": path_joiner(self.data_path, "item_mapping.tsv"),
            "entity_mapping": path_joiner(self.data_path, "entity_mapping.tsv"),
        }

        loader = get_loader(config)

        assert loader.side_information["KGTriples"].materialization == Materialization.MEMORY


class TestInteractionsTextualAttributes:
    data_path = path_joiner(data_folder, "interactions_textual")

    def test_load_keys_rows_by_user_item_pair(self):
        config = {
            "dataloader": "InteractionsTextualAttributes",
            "interaction_features": path_joiner(self.data_path, "features.npy"),
            "interaction_ids": path_joiner(self.data_path, "interactions.tsv"),
        }

        payloads, _, _ = load_data(config)

        payload = payloads["interaction_features"]
        assert len(payload.row_ids) > 0
        assert payload.to_dense().shape[1] == 8

    def test_materialization_memory_override_returns_dense_payload(self):
        config = {
            "dataloader": "InteractionsTextualAttributes",
            "interaction_features": path_joiner(self.data_path, "features.npy"),
            "interaction_ids": path_joiner(self.data_path, "interactions.tsv"),
        }
        before_first_load = lambda loader: setattr(loader, "materialization", Materialization.MEMORY)
    
        payloads, _, _ = load_data(config, before_first_load)

        payload = payloads["interaction_features"]
        assert payload.row_loader is None
        assert payload.dense is not None


class TestTextualAttribute:
    data_path = path_joiner(data_folder, "textual_attribute")

    def test_load_returns_item_features_aligned_to_the_train_fold(self):
        config = {
            "dataloader": "TextualAttribute",
            "textual_features": path_joiner(self.data_path, "features.npy"),
        }

        payloads, fold, _ = load_data(config)
        dense = payloads["item_features"].to_dense()

        assert dense.shape == (fold.train_set.dims[1], 8)

    def test_materialization_memory_override_returns_dense_payload(self):
        config = {
            "dataloader": "TextualAttribute",
            "textual_features": path_joiner(self.data_path, "features.npy"),
        }
        before_first_load=lambda loader: setattr(loader, "materialization", Materialization.MEMORY)

        payloads, _, _ = load_data(config, before_first_load)

        payload = payloads["item_features"]
        assert payload.row_loader is None
        assert payload.dense is not None


class TestVisualAttributes:
    data_path = path_joiner(data_folder, "visual_attributes")

    def test_load_uses_row_loader_for_mmap_default(self):
        config = {
            "dataloader": "VisualAttributes",
            "visual_features": path_joiner(self.data_path, "features.npy"),
        }

        payloads, fold, _ = load_data(config)

        payload = payloads["visual_features"]
        assert payload.dense is None
        assert payload.row_loader is not None
        assert payload.to_dense().shape == (fold.train_set.dims[1], 16)

    def test_materialization_memory_override_returns_dense_payload(self):
        config = {
            "dataloader": "VisualAttributes",
            "visual_features": path_joiner(self.data_path, "features.npy"),
        }
        before_first_load=lambda loader: setattr(loader, "materialization", Materialization.MEMORY)

        payloads, _, _ = load_data(config, before_first_load)

        payload = payloads["visual_features"]
        assert payload.row_loader is None
        assert payload.dense is not None

    def test_keeps_only_the_items_with_every_configured_feature(self):
        config = {
            "dataloader": "VisualAttributes",
            "visual_features": path_joiner(self.data_path, "features.npy"),
            "visual_pca_features": path_joiner(self.data_path, "pca_features.npy"),
        }
        before_first_load = lambda loader: setattr(loader, "materialization", Materialization.MEMORY)

        payloads, fold, _ = load_data(config, before_first_load)

        # Only items 1..40 have PCA features
        _, items = fold.get_users_items()
        assert set(items) <= {str(i) for i in range(1, 41)}
        assert payloads["visual_features"].shape == (len(items), 16)
        assert payloads["visual_pca_features"].shape == (len(items), 4)

    def test_rows_follow_the_ids_file(self):
        config = {
            "dataloader": "VisualAttributes",
            "visual_pca_features": path_joiner(self.data_path, "pca_features.npy"),
        }
        before_first_load = lambda loader: setattr(loader, "materialization", Materialization.MEMORY)

        payloads, fold, _ = load_data(config, before_first_load)

        # The ids file lists the items from 40 down to 1
        matrix = np.load(path_joiner(self.data_path.format("modular_loaders"), "pca_features.npy"))
        _, inverse_items = fold.get_inverse_mappings()
        expected = [matrix[40 - int(inverse_items[i])] for i in range(len(inverse_items))]
        assert np.array_equal(payloads["visual_pca_features"].dense, np.array(expected))


class TestWordsTextualAttributes:
    data_path = path_joiner(data_folder, "words_textual")

    def test_load_returns_tokens_and_vocab_embeddings(self):
        config = {
            "dataloader": "WordsTextualAttributes",
            "users_vocabulary_features": path_joiner(self.data_path, "users_vocab.npy"),
            "items_vocabulary_features": path_joiner(self.data_path, "items_vocab.npy"),
            "users_tokens": path_joiner(self.data_path, "users_tokens.json"),
            "items_tokens": path_joiner(self.data_path, "items_tokens.json")
        }

        payloads, _, loader = load_data(config)
        words = loader.side_information["WordsTextualAttributes"]

        assert set(payloads.keys()) == {"tokens", "users_vocab_embeddings", "items_vocab_embeddings"}
        assert payloads["users_vocab_embeddings"].shape == (60, 8)
        assert payloads["items_vocab_embeddings"].shape == (60, 8)
        # `tokens` merges user *and* item ids into one flat id space
        assert len(payloads["tokens"].tokens) == len(words.users | words.items)
        padded, _ = payloads["tokens"].to_padded_ids(max_len=3)
        assert padded.shape[0] == len(words.users | words.items)


class TestCrossLoaderIntersection:
    data_path = path_joiner(data_folder, "cross_loader_intersection")

    def test_final_universe_is_intersection_of_every_loader(self):
        config = [
            {
                "dataloader": "ItemAttributes",
                "attribute_file": path_joiner(self.data_path, "attrs.tsv")
            },
            {
                "dataloader": "ChainedKG",
                "map": path_joiner(self.data_path, "map.tsv"),
                "features": path_joiner(self.data_path, "features.tsv"),
                "properties": path_joiner(self.data_path, "properties.txt"),
                "threshold": 0,
            }
        ]

        loader = get_loader(config)

        # Neither loader alone would produce this: ItemAttributes covers 1..30,
        # ChainedKG covers 21..50 -- only the 21..30 overlap should survive.
        expected = {str(i) for i in range(21, 31)}
        assert set(loader.dataframe["itemId"].unique()) == expected
        assert loader.side_information["ItemAttributes"].get_mapped()[1] == expected
        assert loader.side_information["ChainedKG"].get_mapped()[1] == expected


class TestCrossLoaderIntersectionFailures:

    @pytest.mark.parametrize("config", [
        # kg_train's entities match no item, through item_mapping or the identity bridge
        {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(data_folder, "kg_triples", "kg_train_direct_unmatched.txt"),
            "item_mapping": path_joiner(data_folder, "kg_triples", "item_mapping_unmatched.tsv"),
        },
        {
            "dataloader": "KGTriples",
            "kg_train": path_joiner(data_folder, "kg_triples", "kg_train_direct.txt"),
        },
    ])
    def test_loader_sharing_no_item_with_the_dataset_raises(self, config):
        with pytest.raises(ValueError, match="shares no users or items with the dataset"):
            get_loader(config)


if __name__ == '__main__':
    pytest.main()
