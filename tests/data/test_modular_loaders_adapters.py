import weakref

import pytest
import numpy as np
import scipy.sparse as sp

from elliot.dataset import FoldSideInfo
from elliot.dataset.modular_loaders import AbstractLoader, SideInformation
from elliot.dataset.modular_loaders.build import (
    feature_map_to_sparse,
    npy_matrix_to_embedding_payload,
    pairwise_ids_from_raw,
    pairwise_raw_to_embedding_payload,
    public_id_map,
    triples_to_graph_payload
)
from elliot.dataset.modular_loaders.formats import EmbeddingPayload, GraphPayload, TextPayload
from elliot.namespace import SideInformationConfig, GeneralReaderConfig
from elliot.utils.enums import EntityAxis, Materialization
from elliot.utils.folder import path_joiner

from tests.data import data_folder


class _FakeItemLoader(AbstractLoader):
    """Minimal `AbstractLoader` whose `load()` turns its item domain into a one-column
    `EmbeddingPayload` valued by the public id itself, so a remapped row's value
    directly reveals which public id ended up there.
    """

    provides = "item_features"
    format = "embedding"
    entity_axis = {"item_features": EntityAxis.ITEM}

    def load(self):
        row_ids = sorted(self.items)
        id_map = {i: idx for idx, i in enumerate(row_ids)}
        dense = np.array([[float(i)] for i in row_ids])
        return {"item_features": EmbeddingPayload(dense=dense, row_ids=row_ids, id_map=id_map, shape=dense.shape)}


class _FakeGraphLikeLoader(_FakeItemLoader):
    """`_FakeItemLoader` that opts no key into `entity_axis` (`EntityAxis.NONE`)."""

    entity_axis = {}

    def load(self):
        return {"item_features": object()}


# build: raw data -> canonical payload

class TestBuild:
    npy_matrix = np.load(
        path_joiner(data_folder.format("modular_loaders"), "npy_matrix", "features.npy"), mmap_mode="r"
    )
    npy_matrix_rows = {"1": 0, "2": 1}

    def test_public_id_map_sorts_numeric_ids_by_value_before_the_others(self):
        assert public_id_map({"b", "10", "a", "2"}) == {"2": 0, "10": 1, "a": 2, "b": 3}

    def test_public_id_map_places_priority_ids_first(self):
        # "9" is not among the ids, so it is dropped
        id_map = public_id_map({"1", "2", "3", "x"}, priority=["3", "9"])
        assert id_map == {"3": 0, "1": 1, "2": 2, "x": 3}

    def test_npy_matrix_memory_copies_the_rows_of_the_domain_in_its_order(self):
        payload = npy_matrix_to_embedding_payload(
            self.npy_matrix, self.npy_matrix_rows, {"2": 0, "1": 1}, Materialization.MEMORY
        )

        assert payload.row_loader is None
        assert not isinstance(payload.dense, np.memmap)
        assert payload.dense.tolist() == [[3.0, 4.0], [1.0, 2.0]]
        assert payload.row_ids == ["2", "1"]

    def test_npy_matrix_memory_keeps_only_the_domain(self):
        payload = npy_matrix_to_embedding_payload(
            self.npy_matrix, self.npy_matrix_rows, {"2": 0}, Materialization.MEMORY
        )

        assert payload.shape == (1, 2)
        assert payload.dense.tolist() == [[3.0, 4.0]]

    def test_npy_matrix_lazy_returns_row_loader_with_plain_copies(self):
        payload = npy_matrix_to_embedding_payload(
            self.npy_matrix, self.npy_matrix_rows, {"2": 0, "1": 1}, Materialization.LAZY
        )

        assert payload.dense is None
        row = payload.row_loader(0)
        assert not isinstance(row, np.memmap)
        assert row.tolist() == [3.0, 4.0]

    def test_npy_matrix_mmap_returns_row_loader_with_memmapped_rows(self):
        payload = npy_matrix_to_embedding_payload(
            self.npy_matrix, self.npy_matrix_rows, {"2": 0, "1": 1}, Materialization.MMAP
        )

        assert payload.dense is None
        row = payload.row_loader(1)
        assert isinstance(row, np.memmap)
        assert row.tolist() == [1.0, 2.0]

    def test_npy_matrix_mmap_materializes_plain_copies(self):
        payload = npy_matrix_to_embedding_payload(
            self.npy_matrix, self.npy_matrix_rows, {"1": 0, "2": 1}, Materialization.MMAP
        )

        dense = payload.to_dense()
        assert not isinstance(dense, np.memmap)
        assert dense.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    def test_feature_map_to_sparse(self):
        sparse = feature_map_to_sparse({1: [0, 2], 2: [1]}, {1: 0, 2: 1}, n_cols=3)
        assert sparse.shape == (2, 3)
        assert sparse.toarray().tolist() == [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]

    def test_pairwise_ids_from_raw_adjacency_list_layout(self):
        assert pairwise_ids_from_raw({"1": ["2", "3"]}) == {"1", "2", "3"}

    def test_pairwise_ids_from_raw_weighted_pair_key_layout(self):
        assert pairwise_ids_from_raw({"1_2": 0.5, "2_3": 0.75}) == {"1", "2", "3"}

    def test_pairwise_ids_from_raw_keeps_ids_as_raw_strings(self):
        # JSON numbers become their text, and "001" stays distinct from "1"
        assert pairwise_ids_from_raw({"001": [1, "1"]}) == {"001", "1"}

    def test_triples_to_graph_payload_remaps_raw_ids_and_keeps_them_in_id2entity(self):
        payload = triples_to_graph_payload(
            triples=[("m.a", "likes", "m.b")],
            entity2id={"m.a": 0, "m.b": 1},
            relation2id={"likes": 0},
            item_entity_map={"1": 0}
        )
        assert payload.heads.tolist() == [0] and payload.tails.tolist() == [1]
        assert payload.id2entity == {0: "m.a", 1: "m.b"}
        assert payload.id2relation == {0: "likes"}

    def test_triples_to_graph_payload_omits_id2entity_when_raw_ids_are_already_final(self):
        payload = triples_to_graph_payload(
            triples=[("0", "0", "1")],
            entity2id={"0": 0, "1": 1},
            relation2id={"0": 0},
            item_entity_map={}
        )
        assert payload.id2entity is None
        assert payload.id2relation is None

    def test_triples_to_graph_payload_without_remap_reads_final_ids_from_the_triples(self):
        payload = triples_to_graph_payload(
            triples=[("3", "1", "4")],
            entity2id={"f.x": "3", "f.y": "4"},
            relation2id={"rel": "1"},
            item_entity_map={},
            remap_entity=False,
            remap_relation=False
        )
        assert (payload.heads.tolist(), payload.relations.tolist(), payload.tails.tolist()) == ([3], [1], [4])
        assert payload.id2entity == {3: "f.x", 4: "f.y"}
        assert payload.id2relation == {1: "rel"}


# formats: each canonical payload turned into model-ready arrays/tensors (`to_*`) and
# remapped from the global (public-id) domain into one fold's private-id view (`remap`)

class TestEmbeddingPayload:

    def test_to_dense_from_sparse(self):
        sparse = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
        payload = EmbeddingPayload(sparse=sparse, row_ids=[10, 20], id_map={10: 0, 20: 1})
        dense = payload.to_dense(ids=[20, 10])
        assert np.array_equal(dense, np.array([[0.0, 1.0], [1.0, 0.0]]))

    def test_to_dense_from_row_loader(self):
        vectors = {0: np.array([1.0, 2.0]), 1: np.array([3.0, 4.0])}
        payload = EmbeddingPayload(row_loader=lambda idx: vectors[idx], row_ids=[10, 11], id_map={10: 0, 11: 1})
        dense = payload.to_dense()
        assert np.array_equal(dense, np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_read_rows_holds_one_loaded_row_at_a_time(self):
        # A memory-mapped row keeps its file open while referenced
        loaded = []
        alive_at_read = []

        def row_loader(idx):
            alive_at_read.append(sum(ref() is not None for ref in loaded))
            row = np.array([idx, 10.0 * idx])
            loaded.append(weakref.ref(row))
            return row

        payload = EmbeddingPayload(row_loader=row_loader, shape=(3, 2))
        rows = payload.read_rows([2, 0, 1])

        assert np.array_equal(rows, np.array([[2.0, 20.0], [0.0, 0.0], [1.0, 10.0]]))
        assert alive_at_read == [0, 0, 0]

    def test_to_sparse_from_dense(self):
        payload = EmbeddingPayload(dense=np.array([[1.0, 0.0]]))
        sparse = payload.to_sparse()
        assert sparse.shape == (1, 2)

    def test_remap_reindexes_dense_rows_to_private_order(self):
        payload = EmbeddingPayload(
            dense=np.array([[10.0], [20.0], [30.0], [40.0]]),
            row_ids=[10, 20, 30, 40],
            id_map={10: 0, 20: 1, 30: 2, 40: 3},
        )
        # Fold covers a reordered subset: private id 0 -> public 30, private id 1 -> public 10
        view = payload.remap(inv_mapping=[30, 10])

        assert view.dense.tolist() == [[30.0], [10.0]]
        assert view.id_map == {0: 0, 1: 1}
        assert view.row_ids == [0, 1]

    def test_remap_wraps_row_loader_without_calling_it_eagerly(self):
        calls = []

        def row_loader(row):
            calls.append(row)
            return np.array([row * 10.0])

        payload = EmbeddingPayload(row_loader=row_loader, row_ids=[10, 20], id_map={10: 0, 20: 1}, shape=(2, 1))
        view = payload.remap(inv_mapping=[20, 10])

        assert calls == []  # nothing read yet
        assert view.row_loader(0).tolist() == [10.0]  # private 0 -> public 20 -> row 1
        assert calls == [1]

    def test_remap_square_pairwise_payload_on_both_axes(self):
        # item-item: public 1<->2 similar, public 3 unrelated
        payload = pairwise_raw_to_embedding_payload({"1": [2], "2": [1]}, {"1": 0, "2": 1, "3": 2})

        dense = payload.remap(inv_mapping=["3", "1", "2"]).sparse.toarray()

        assert dense.shape == (3, 3)
        assert dense[1, 2] == 1.0  # private 1 (public 1) <-> private 2 (public 2)
        assert dense[0].sum() == 0  # private 0 (public 3) has no similarities

    def test_remap_pairs_rekeys_pairs_and_drops_pairs_outside_the_fold(self):
        payload = EmbeddingPayload(
            dense=np.array([[1.0], [2.0]]),
            row_ids=[(100, 1), (100, 2)],
            id_map={(100, 1): 0, (100, 2): 1},
        )
        # This fold only knows item 1 (item 2 belongs to another fold), and remaps
        # user 100 -> private 0, item 1 -> private 0
        view = payload.remap_pairs(u_map={100: 0}, i_map={1: 0})

        assert view.id_map == {(0, 0): 0}
        assert view.row_ids == [(0, 0)]
        assert view.dense is payload.dense  # rows themselves are never copied/reordered


class TestEmbeddingPayloadFailures:

    def test_remap_raises_on_fold_id_missing_from_loader_domain(self):
        payload = EmbeddingPayload(dense=np.array([[1.0]]), row_ids=[10], id_map={10: 0})
        with pytest.raises(KeyError):
            payload.remap(inv_mapping=[10, 999])


class TestTextPayload:

    def test_to_padded_ids(self):
        payload = TextPayload(tokens={1: [5, 6, 7], 2: [8]}, id_map={1: 0, 2: 1})
        padded, lengths = payload.to_padded_ids(max_len=4)
        assert padded.shape == (2, 4)
        assert lengths.tolist() == [3, 1]
        assert padded[0].tolist() == [5, 6, 7, 0]

    def test_remap_reindexes_tokens_to_private_order(self):
        payload = TextPayload(tokens={10: [1, 2], 20: [3]}, id_map={10: 0, 20: 1}, vocab_size=100)
        view = payload.remap(inv_mapping=[20, 10])
        assert view.tokens == {0: [3], 1: [1, 2]}
        assert view.id_map == {0: 0, 1: 1}


class TestTextPayloadFailures:

    def test_remap_raises_on_fold_id_missing_from_loader_domain(self):
        payload = TextPayload(tokens={10: [1]}, id_map={10: 0})
        with pytest.raises(KeyError):
            payload.remap(inv_mapping=[10, 20])


class TestGraphPayload:

    @staticmethod
    def _repeated_triples():
        # (0, 2) repeated with the same relation (5); (1, 3) appears with two distinct
        # relations (5 and 6)
        return GraphPayload(
            heads=np.array([0, 0, 1, 1, 1]),
            relations=np.array([5, 5, 5, 5, 6]),
            tails=np.array([2, 2, 3, 3, 3]),
        )

    def test_to_edge_index_and_adjacency(self):
        payload = GraphPayload(
            heads=np.array([0, 1]),
            relations=np.array([1, 1]),
            tails=np.array([1, 2]),
            id2entity={0: 0, 1: 1, 2: 2},
            id2relation={1: 10},
        )
        assert payload.to_edge_index().shape == (2, 2)
        assert payload.to_adjacency(n_nodes=3).nnz == 4  # symmetrized

    def test_to_edge_index_keeps_repeated_edges(self):
        # The untyped edge index keeps one edge per occurrence
        edge_index = self._repeated_triples().to_edge_index()

        assert edge_index.tolist() == [[0, 0, 1, 1, 1], [2, 2, 3, 3, 3]]

    def test_to_typed_edge_index_drops_repeated_head_tail_relation_triples(self):
        # (0, 2) collapses; (1, 3) keeps both relations - 3 unique triples overall
        edge_index, edge_type = self._repeated_triples().to_typed_edge_index()

        assert edge_index.shape == (2, 3)
        triples = set(zip(edge_index[0].tolist(), edge_index[1].tolist(), edge_type.tolist()))
        assert triples == {(0, 2, 5), (1, 3, 5), (1, 3, 6)}

    def test_to_item_entity_tensor_follows_private_item_order(self):
        payload = GraphPayload(item_entity_map={0: 3, 1: 1})
        assert payload.to_item_entity_tensor().tolist() == [3, 1]

    def test_remap_rekeys_only_item_entity_map(self):
        payload = GraphPayload(
            heads=np.array([0]),
            relations=np.array([0]),
            tails=np.array([1]),
            n_entities=2,
            n_relations=1,
            item_entity_map={10: 0, 20: 1},
        )
        view = payload.remap(inv_mapping=[20, 10])

        assert view.item_entity_map == {0: 1, 1: 0}
        assert view.heads is payload.heads  # the KG's own id space is shared, not copied


class TestGraphPayloadFailures:

    def test_remap_raises_on_fold_id_missing_from_loader_domain(self):
        payload = GraphPayload(item_entity_map={10: 0})
        with pytest.raises(KeyError):
            payload.remap(inv_mapping=[10, 20])


# FoldSideInfo: the remap above, applied automatically per fold by `FoldSideInfo.get()`

class TestFoldSideInfo:

    @staticmethod
    def _side_info(items, cls=_FakeItemLoader, name="FakeItemLoader"):
        ns = SideInformationConfig(dataloader="", reader=GeneralReaderConfig(sep="\t", header=False))
        return SideInformation({name: cls(users={100}, items=items, side_info_config=ns)})

    @staticmethod
    def _fold(items_public_order, side_info, user=100):
        # The fold-private item order is exactly `items_public_order`: deliberately
        # not sorted nor a superset of the loader's domain, to stress the general remap
        i_map = {item: idx for idx, item in enumerate(items_public_order)}
        return FoldSideInfo(
            side_info=side_info,
            mappings=({user: 0}, i_map),
            inv_mappings=([user], list(items_public_order))
        )

    def test_get_returns_a_cached_view_in_the_folds_private_order(self):
        side_info = self._side_info({10, 20, 30, 40})
        # A reordered subset of the loader's domain: a naive "row index == private id"
        # read would get it wrong
        fold = self._fold([30, 10], side_info)

        payloads = fold.get("FakeItemLoader")

        assert payloads["item_features"].dense.tolist() == [[30.0], [10.0]]
        assert fold.get("FakeItemLoader") is payloads

    def test_two_folds_with_different_private_orders_each_get_their_own_view(self):
        side_info = self._side_info({10, 20, 30, 40})
        fold_a = self._fold([10, 20], side_info)
        fold_b = self._fold([40, 20, 10], side_info)

        assert fold_a.get("FakeItemLoader")["item_features"].dense.tolist() == [[10.0], [20.0]]
        assert fold_b.get("FakeItemLoader")["item_features"].dense.tolist() == [[40.0], [20.0], [10.0]]

    def test_marked_as_done_drops_every_folds_cached_view(self):
        side_info = self._side_info({10, 20, 30, 40})
        fold_a = self._fold([10, 20], side_info)
        fold_b = self._fold([30, 40], side_info)
        fold_a.get("FakeItemLoader")
        fold_b.get("FakeItemLoader")
        assert fold_a._views.get("FakeItemLoader") is not None
        assert fold_b._views.get("FakeItemLoader") is not None

        side_info.mapped_uses(["FakeItemLoader"])
        side_info.marked_as_done("FakeItemLoader")

        assert fold_a._views.get("FakeItemLoader") is None
        assert fold_b._views.get("FakeItemLoader") is None
        # The shared payload itself is gone too, so a further request rebuilds it
        assert side_info._payloads["FakeItemLoader"] is None

    def test_payload_with_no_entity_axis_is_returned_unremapped(self):
        side_info = self._side_info({10, 20}, cls=_FakeGraphLikeLoader, name="GraphLike")
        fold = self._fold([10, 20], side_info)

        payloads = fold.get("GraphLike")

        assert payloads["item_features"] is side_info.get_payload("GraphLike")["item_features"]


if __name__ == '__main__':
    pytest.main()
