import pytest
import numpy as np
import scipy.sparse as sp
import torch

from elliot.dataset import FoldSideInfo
from elliot.dataset.modular_loaders import AbstractLoader, SideInformation
from elliot.dataset.modular_loaders.build import (
    feature_map_to_sparse,
    npy_folder_to_embedding_payload,
    pairwise_ids_from_raw,
    pairwise_raw_to_embedding_payload,
    public_id_map,
    rows_to_embedding_payload,
    triples_to_graph_payload
)
from elliot.dataset.modular_loaders.formats import EmbeddingPayload, GraphPayload, TextPayload
from elliot.dataset.modular_loaders.materialize import (
    dedupe_edges,
    embedding_to_dense,
    embedding_to_sparse,
    graph_triples_to_adjacency,
    graph_triples_to_edge_index,
    text_to_padded_ids
)
from elliot.dataset.modular_loaders.remap import (
    remap_embedding_payload,
    remap_pair_payload,
    remap_text_payload
)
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
    npy_folder_path = path_joiner(data_folder.format("modular_loaders"), "npy_folder")

    @staticmethod
    def _row_reader_and_calls():
        calls = []

        def row_reader(entity_id, mmap_mode):
            calls.append((entity_id, mmap_mode))
            return np.array([entity_id, entity_id * 2], dtype=np.float32)

        return row_reader, calls

    def test_public_id_map_sorts_numeric_ids_by_value_before_the_others(self):
        assert public_id_map({"b", "10", "a", "2"}) == {"2": 0, "10": 1, "a": 2, "b": 3}

    def test_public_id_map_places_priority_ids_first(self):
        # "9" is not among the ids, so it is dropped
        id_map = public_id_map({"1", "2", "3", "x"}, priority=["3", "9"])
        assert id_map == {"3": 0, "1": 1, "2": 2, "x": 3}

    def test_rows_to_embedding_payload_memory_reads_every_row_upfront(self):
        row_reader, calls = self._row_reader_and_calls()

        payload = rows_to_embedding_payload(Materialization.MEMORY, {10: 0, 20: 1}, (2,), row_reader)

        assert payload.row_loader is None
        assert np.array_equal(payload.dense, np.array([[10.0, 20.0], [20.0, 40.0]]))
        assert set(calls) == {(10, None), (20, None)}

    def test_rows_to_embedding_payload_lazy_defers_reads_with_no_mmap_mode(self):
        row_reader, calls = self._row_reader_and_calls()

        payload = rows_to_embedding_payload(Materialization.LAZY, {10: 0, 20: 1}, (2,), row_reader)

        assert payload.dense is None
        assert calls == []  # nothing read until a row is actually requested
        assert np.array_equal(payload.row_loader(1), np.array([20.0, 40.0]))
        assert calls == [(20, None)]

    def test_rows_to_embedding_payload_mmap_defers_reads_with_r_mmap_mode(self):
        row_reader, calls = self._row_reader_and_calls()

        payload = rows_to_embedding_payload(Materialization.MMAP, {10: 0, 20: 1}, (2,), row_reader)

        assert payload.dense is None
        assert calls == []
        payload.row_loader(0)
        assert calls == [(10, "r")]

    def test_npy_folder_memory_returns_plain_dense_array(self):
        payload = npy_folder_to_embedding_payload(self.npy_folder_path, {1: 0, 2: 1}, (2,), Materialization.MEMORY)

        assert payload.row_loader is None
        assert not isinstance(payload.dense, np.memmap)
        assert np.array_equal(payload.dense, np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_npy_folder_lazy_returns_row_loader_with_plain_copies(self):
        payload = npy_folder_to_embedding_payload(self.npy_folder_path, {1: 0, 2: 1}, (2,), Materialization.LAZY)

        assert payload.dense is None
        row = payload.row_loader(0)
        assert not isinstance(row, np.memmap)
        assert np.array_equal(row, np.array([1.0, 2.0]))

    def test_npy_folder_mmap_returns_row_loader_with_memmapped_rows(self):
        payload = npy_folder_to_embedding_payload(self.npy_folder_path, {1: 0, 2: 1}, (2,), Materialization.MMAP)

        assert payload.dense is None
        row = payload.row_loader(0)
        assert isinstance(row, np.memmap)
        assert np.array_equal(row, np.array([1.0, 2.0]))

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


# materialize: canonical payload -> model-ready array/tensor

class TestMaterialize:

    def test_embedding_to_dense_from_sparse(self):
        sparse = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
        payload = EmbeddingPayload(sparse=sparse, row_ids=[10, 20], id_map={10: 0, 20: 1})
        dense = embedding_to_dense(payload, ids=[20, 10])
        assert np.array_equal(dense, np.array([[0.0, 1.0], [1.0, 0.0]]))

    def test_embedding_to_dense_from_row_loader(self):
        vectors = {0: np.array([1.0, 2.0]), 1: np.array([3.0, 4.0])}
        payload = EmbeddingPayload(row_loader=lambda idx: vectors[idx], row_ids=[10, 11], id_map={10: 0, 11: 1})
        dense = embedding_to_dense(payload)
        assert np.array_equal(dense, np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_embedding_to_sparse_from_dense(self):
        sparse = embedding_to_sparse(EmbeddingPayload(dense=np.array([[1.0, 0.0]])))
        assert sparse.shape == (1, 2)

    def test_text_to_padded_ids(self):
        payload = TextPayload(tokens={1: [5, 6, 7], 2: [8]}, id_map={1: 0, 2: 1})
        padded, lengths = text_to_padded_ids(payload, max_len=4)
        assert padded.shape == (2, 4)
        assert lengths.tolist() == [3, 1]
        assert padded[0].tolist() == [5, 6, 7, 0]

    def test_graph_triples_to_edge_index_and_adjacency(self):
        payload = GraphPayload(
            heads=np.array([0, 1]),
            relations=np.array([1, 1]),
            tails=np.array([1, 2]),
            id2entity={0: 0, 1: 1, 2: 2},
            id2relation={1: 10},
        )
        assert graph_triples_to_edge_index(payload).shape == (2, 2)
        assert graph_triples_to_adjacency(payload, n_nodes=3).nnz == 4  # symmetrized

    def test_dedupe_edges_drops_repeated_head_tail_relation_triples(self):
        # (0, 2) repeated with the same relation (5, collapses); (1, 3) appears with
        # two distinct relations (5 and 6, both kept) - 3 unique triples overall.
        edge_index = torch.tensor([[0, 0, 1, 1, 1], [2, 2, 3, 3, 3]])
        edge_attr = torch.tensor([5, 5, 5, 5, 6])

        deduped_index, deduped_attr = dedupe_edges(edge_index, edge_attr)

        assert deduped_index.shape == (2, 3)
        triples = set(zip(deduped_index[0].tolist(), deduped_index[1].tolist(), deduped_attr.tolist()))
        assert triples == {(0, 2, 5), (1, 3, 5), (1, 3, 6)}

    def test_dedupe_edges_without_attr_ignores_relation(self):
        # Same raw edges as above, but with no edge_attr: (0, 2) and (1, 3) collapse
        # to one edge each regardless of the (dropped) relation.
        deduped_index = dedupe_edges(torch.tensor([[0, 0, 1, 1, 1], [2, 2, 3, 3, 3]]))

        assert deduped_index.shape == (2, 2)
        assert set(zip(deduped_index[0].tolist(), deduped_index[1].tolist())) == {(0, 2), (1, 3)}


# remap: global (public-id) payload -> one fold's private-id view

class TestRemap:

    def test_embedding_payload_reindexes_dense_rows_to_private_order(self):
        payload = EmbeddingPayload(
            dense=np.array([[10.0], [20.0], [30.0], [40.0]]),
            row_ids=[10, 20, 30, 40],
            id_map={10: 0, 20: 1, 30: 2, 40: 3},
        )
        # Fold covers a reordered subset: private id 0 -> public 30, private id 1 -> public 10
        view = remap_embedding_payload(payload, inv_mapping=[30, 10])

        assert view.dense.tolist() == [[30.0], [10.0]]
        assert view.id_map == {0: 0, 1: 1}
        assert view.row_ids == [0, 1]

    def test_embedding_payload_wraps_row_loader_without_calling_it_eagerly(self):
        calls = []

        def row_loader(row):
            calls.append(row)
            return np.array([row * 10.0])

        payload = EmbeddingPayload(row_loader=row_loader, row_ids=[10, 20], id_map={10: 0, 20: 1}, shape=(2, 1))
        view = remap_embedding_payload(payload, inv_mapping=[20, 10])

        assert calls == []  # nothing read yet
        assert view.row_loader(0).tolist() == [10.0]  # private 0 -> public 20 -> row 1
        assert calls == [1]

    def test_embedding_payload_remaps_square_pairwise_payload_on_both_axes(self):
        # item-item: public 1<->2 similar, public 3 unrelated
        payload = pairwise_raw_to_embedding_payload({"1": [2], "2": [1]}, {"1": 0, "2": 1, "3": 2})

        dense = remap_embedding_payload(payload, inv_mapping=["3", "1", "2"]).sparse.toarray()

        assert dense.shape == (3, 3)
        assert dense[1, 2] == 1.0  # private 1 (public 1) <-> private 2 (public 2)
        assert dense[0].sum() == 0  # private 0 (public 3) has no similarities

    def test_text_payload_reindexes_tokens_to_private_order(self):
        payload = TextPayload(tokens={10: [1, 2], 20: [3]}, id_map={10: 0, 20: 1}, vocab_size=100)
        view = remap_text_payload(payload, inv_mapping=[20, 10])
        assert view.tokens == {0: [3], 1: [1, 2]}
        assert view.id_map == {0: 0, 1: 1}

    def test_pair_payload_rekeys_pairs_and_drops_pairs_outside_the_fold(self):
        payload = EmbeddingPayload(
            dense=np.array([[1.0], [2.0]]),
            row_ids=[(100, 1), (100, 2)],
            id_map={(100, 1): 0, (100, 2): 1},
        )
        # This fold only knows item 1 (item 2 belongs to another fold), and remaps
        # user 100 -> private 0, item 1 -> private 0
        view = remap_pair_payload(payload, u_map={100: 0}, i_map={1: 0})

        assert view.id_map == {(0, 0): 0}
        assert view.row_ids == [(0, 0)]
        assert view.dense is payload.dense  # rows themselves are never copied/reordered


class TestRemapFailures:

    def test_embedding_payload_raises_on_fold_id_missing_from_loader_domain(self):
        payload = EmbeddingPayload(dense=np.array([[1.0]]), row_ids=[10], id_map={10: 0})
        with pytest.raises(KeyError):
            remap_embedding_payload(payload, inv_mapping=[10, 999])

    def test_text_payload_raises_on_fold_id_missing_from_loader_domain(self):
        payload = TextPayload(tokens={10: [1]}, id_map={10: 0})
        with pytest.raises(KeyError):
            remap_text_payload(payload, inv_mapping=[10, 20])


# FoldSideInfo: the remap above, applied automatically per fold by `FoldSideInfo.get()`

class TestFoldSideInfo:

    @staticmethod
    def _side_info(items, cls=_FakeItemLoader, name="FakeItemLoader"):
        ns = SideInformationConfig(dataloader="", reader=GeneralReaderConfig(sep="\t", header=False))
        return SideInformation({name: cls(users={100}, items=items, ns=ns, logger=None)})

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
