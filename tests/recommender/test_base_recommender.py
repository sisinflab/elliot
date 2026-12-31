import pytest
import numpy as np
import scipy.sparse as sp
import torch
from types import SimpleNamespace

from elliot.dataset.modular_loaders.formats import EmbeddingPayload, GraphPayload
from elliot.recommender.base_recommender import (
    GANMixin, GraphMixin, KnowledgeAwareMixin, NumpyRecommender, PretrainMixin, TorchRecommender
)
from elliot.recommender.modules import Similarity
from elliot.utils.enums import ModelType

# 2 users, 3 items: user 0 rated items 0 and 2, user 1 rated item 1
train = sp.csr_matrix(np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32))
interactions = SimpleNamespace(sparse=train, sparse_tensor=torch.tensor(train.toarray()).to_sparse())

# Knowledge graph of 5 entities: items 0, 1, 2 are entities 1, 2, 0; items 0 and 2
# are (relation 0, entity 3), item 1 (relation 1, entity 4), as entity 3, which is no item
kg_triples = GraphPayload(
    heads=np.array([1, 1, 0, 2, 3]),
    relations=np.array([0, 0, 0, 1, 1]),
    tails=np.array([3, 3, 3, 4, 4]),
    n_entities=5,
    n_relations=2,
    item_entity_map={0: 1, 1: 2, 2: 0}
)


class _FakeNumpy(NumpyRecommender):
    """Numpy model holding only what its state reads: a similarity matrix and an array."""

    def __init__(self, *args):
        self.similarity_matrix = Similarity(train, num_neighbors=1)
        self.weights = np.zeros(3)
        self.params_to_save = ["similarity_matrix", "weights"]

    def train_step(self, batch, *args):
        pass

    def predict(self, user_indices, item_indices=None, **kwargs):
        pass


class _FakeTorch(TorchRecommender):
    """Torch model of a single weight, optimized by Adam at a given learning rate,
    holding only what the helpers of its superclass read."""

    def __init__(self, lr=0.1):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self._device = torch.device("cpu")
        self._eval_cache = {}
        self._epoch_cache = {}
        self.eval_variant = None

    def train_step(self, batch, *args):
        pass

    def predict(self, user_indices, item_indices=None, **kwargs):
        pass


class _FakePretrain(PretrainMixin, _FakeTorch):
    factors: int = 8

    def pretrain_step(self, batch, *args):
        pass


class _FakeGAN(GANMixin, _FakeTorch):

    def discriminator_step(self, batch, *args):
        return "d"

    def generator_step(self, batch, *args):
        return "g"


class _FakeGraph(GraphMixin, _FakeTorch):
    """Graph model on the `train` interactions."""

    def __init__(self):
        super().__init__()
        self._interactions = interactions
        self._num_users, self._num_items = train.shape


class _FakeKnowledgeAware(KnowledgeAwareMixin, _FakeNumpy):
    """Numpy model on the `train` interactions and a knowledge graph."""

    loaders = ["kg"]

    def __init__(self, kg):
        self._interactions = interactions
        self._num_users, self._num_items = train.shape
        self._side_info = {"kg": kg}
        super().__init__(None, None, interactions, self._side_info)


def dense(adj):
    """A sparse adjacency over the 5 nodes of `train`, as a dense tensor."""
    row, col, value = adj.coo()
    out = torch.zeros(5, 5)
    out[row, col] = value
    return out


class TestAbstractRecommenderFailures:

    def test_several_procedures(self):
        # A model follows a single training procedure
        with pytest.raises(TypeError, match="PretrainMixin, GANMixin"):
            class _PretrainedGAN(PretrainMixin, GANMixin, _FakeTorch):
                pass


class TestNumpyRecommender:

    @pytest.mark.parametrize("built", [True, False])
    def test_state_of_lazy_matrix(self, built):
        model = _FakeNumpy()
        if built:
            model.similarity_matrix.build()
        state = model.get_model_state()

        # The matrix built, as a sparse tensor (None if computed on demand)
        assert (state["similarity_matrix"] is None) != built

        restored = _FakeNumpy()
        restored.set_model_state(state)

        assert isinstance(restored.similarity_matrix, Similarity)
        assert (restored.similarity_matrix.matrix is None) != built
        if built:
            assert np.allclose(
                restored.similarity_matrix.matrix.toarray(),
                model.similarity_matrix.matrix.toarray()
            )

    def test_state_of_array(self):
        model = _FakeNumpy()
        model.set_model_state({"weights": np.ones(3)})

        assert np.array_equal(model.weights, np.ones(3))

    # Similarities with and without neighbors (an empty matrix)
    @pytest.mark.parametrize("matrix", [train, sp.csr_matrix(train.shape, dtype=np.float32)])
    def test_state_loadable_with_weights_only(self, tmp_path, matrix):
        model = _FakeNumpy()
        model.weights = np.arange(3, dtype=np.float64)
        model.similarity_matrix.matrix = matrix
        path = tmp_path / "state.pth"
        torch.save(model.get_model_state(), path)

        # torch loads only tensors and Python values by default, not numpy objects
        restored = _FakeNumpy()
        restored.set_model_state(torch.load(path, weights_only=True))

        assert isinstance(restored.weights, np.ndarray)
        assert np.array_equal(restored.weights, model.weights)
        assert sp.issparse(restored.similarity_matrix.matrix)
        assert np.array_equal(restored.similarity_matrix.matrix.toarray(), matrix.toarray())

    def test_dataloader_without_sampler_every_epoch(self):
        dataloader = _FakeNumpy().get_training_dataloader(batch_size=1)

        # One step in every epoch, not only in the first one
        assert [list(dataloader) for _ in range(3)] == [[None]] * 3


class TestTorchRecommender:

    def test_state_keeps_optimizer_hyperparameters(self):
        model = _FakeTorch(lr=0.1)
        model.weight.sum().backward()
        model.optimizer.step()
        state = model.get_model_state()

        restored = _FakeTorch(lr=0.01)
        restored.set_model_state(state)

        # The weights and the optimizer's state of the checkpoint,
        # its learning rate the configured one
        assert torch.equal(restored.weight, model.weight)
        assert torch.equal(
            restored.optimizer.state_dict()["state"][0]["exp_avg"],
            model.optimizer.state_dict()["state"][0]["exp_avg"]
        )
        assert restored.optimizer.param_groups[0]["lr"] == 0.01

    def test_cached_per_variant(self):
        model = _FakeTorch().eval()
        calls = []

        def compute():
            calls.append(model.eval_variant)
            return len(calls)

        assert model._cached("x", compute) == model._cached("x", compute) == 1

        # A variant gets values of its own, and the model gets its own back
        model.set_eval_variant("A")
        assert model._cached("x", compute) == 2
        model.set_eval_variant(None)
        assert model._cached("x", compute) == 1
        assert calls == [None, "A"]

    def test_per_epoch(self):
        model = _FakeTorch().train()
        calls = []

        def compute():
            calls.append(1)
            return len(calls)

        # Once per epoch, the evaluations in between included
        assert model._per_epoch("x", compute) == model._per_epoch("x", compute) == 1
        model.eval()
        assert model._per_epoch("x", compute) == 1

        # The trainer starts the next epoch by switching to training
        model.train()
        assert model._per_epoch("x", compute) == 2


class TestPretrainMixin:

    def test_sets_type_and_hyperparameters(self):
        # Its hyperparameters added to the model's own
        assert _FakePretrain.type is ModelType.PRETRAIN
        assert {"factors", "pretrain_epochs"} <= set(_FakePretrain.__annotations__)


class TestPretrainMixinFailures:

    def test_missing_step(self):
        class _NoStep(PretrainMixin, TorchRecommender):
            def predict(self, user_indices, item_indices=None, **kwargs):
                pass

        with pytest.raises(TypeError, match="pretrain_step"):
            _NoStep.__new__(_NoStep)


class TestGANMixin:

    def test_sets_type_and_hyperparameters(self):
        assert _FakeGAN.type is ModelType.GAN
        assert {"d_steps", "g_steps", "d_pretrain_epochs", "g_pretrain_epochs"} <= set(_FakeGAN.__annotations__)

    def test_pretrain_steps_default_to_training_steps(self):
        model = _FakeGAN()

        assert (model.discriminator_pretrain_step(None), model.generator_pretrain_step(None)) == ("d", "g")


class TestGANMixinFailures:

    def test_missing_step(self):
        class _NoGenerator(GANMixin, TorchRecommender):
            def discriminator_step(self, batch, *args):
                pass

            def predict(self, user_indices, item_indices=None, **kwargs):
                pass

        with pytest.raises(TypeError, match="generator_step"):
            _NoGenerator.__new__(_NoGenerator)

    def test_manual_optimization(self):
        # The trainer steps both optimizers: a GAN cannot optimize itself
        with pytest.raises(TypeError, match="manual_optimization"):
            class _ManualGAN(_FakeGAN):
                manual_optimization = True


class TestGraphMixin:

    def test_keeps_type(self):
        class _PretrainedGraph(PretrainMixin, GraphMixin, _FakeTorch):
            def pretrain_step(self, batch, *args):
                pass

        # The type of the superclass, or of the procedure mixin
        assert _FakeGraph.type is ModelType.GRADIENT
        assert _PretrainedGraph.type is ModelType.PRETRAIN

    def test_adj_mat_every_interaction_both_directions(self):
        adj = dense(_FakeGraph().get_adj_mat())

        expected = torch.zeros(5, 5)
        expected[:2, 2:] = torch.tensor(train.toarray())
        expected[2:, :2] = expected[:2, 2:].T
        assert torch.equal(adj, expected)

    def test_adj_mat_normalized(self):
        adj = dense(_FakeGraph().get_adj_mat(normalize=True))

        # D^-0.5 A D^-0.5: user 0 has degree 2, every other node degree 1
        assert adj[0, 2].item() == pytest.approx(2 ** -0.5)
        assert adj[1, 3].item() == pytest.approx(1.0)
        assert torch.equal(adj, adj.T)

    @pytest.mark.parametrize("edges", [
        (np.array([0]), np.array([2])),
        (torch.tensor([0]), torch.tensor([2]))
    ])
    def test_adj_mat_given_edges(self, edges):
        adj = dense(_FakeGraph().get_adj_mat(edges=edges))

        # Only user 0 - item 2 (node 4), in both directions
        assert adj.nonzero().tolist() == [[0, 4], [4, 0]]

    def test_adj_mat_one_direction(self):
        adj = _FakeGraph().get_adj_mat(symmetric=False, normalize=True)
        row, col, _ = adj.coo()

        # Users to items only, normalized by the degrees of users and of items
        assert torch.all(row < 2) and torch.all(col >= 2)
        assert dense(adj)[0, 2].item() == pytest.approx(2 ** -0.5)
        assert dense(adj)[1, 3].item() == pytest.approx(1.0)

    def test_edge_index(self):
        graph = _FakeGraph()

        assert graph.get_edge_index(symmetric=False).tolist() == [[0, 0, 1], [2, 4, 3]]
        assert graph.get_edge_index().shape == (2, 6)


class TestKnowledgeAwareMixin:

    def test_keeps_type(self):
        class _KnowledgeAwareGraph(KnowledgeAwareMixin, GraphMixin, TorchRecommender):
            def predict(self, user_indices, item_indices=None, **kwargs):
                pass

        # Numpy or torch, alone or with another data mixin: the type of the superclass
        assert _FakeKnowledgeAware.type is ModelType.ITERATIVE
        assert _KnowledgeAwareGraph.type is ModelType.GRADIENT

    def test_triples(self):
        model = _FakeKnowledgeAware({"kg_triples": kg_triples})

        # As tensors, on CPU for a numpy model
        assert (model.n_entities, model.n_relations) == (5, 2)
        assert model.item_entity_ids.tolist() == [1, 2, 0]
        assert model.kg_heads.tolist() == [1, 1, 0, 2, 3]
        assert model.kg_heads.device == torch.device("cpu")

    def test_item_features_from_triples(self):
        features = _FakeKnowledgeAware({"kg_triples": kg_triples}).get_item_kg_features()

        # A binary feature per (relation, tail) of the items: (0, 3) and (1, 4)
        assert features.toarray().tolist() == [[1, 0], [0, 1], [1, 0]]

    def test_item_features_given(self):
        given = sp.identity(3, dtype=np.float32, format="csr")
        model = _FakeKnowledgeAware({"item_features": EmbeddingPayload(sparse=given)})

        assert np.array_equal(model.get_item_kg_features().toarray(), given.toarray())
        assert not hasattr(model, "kg_heads")

    def test_interact_mat(self):
        interact = _FakeKnowledgeAware({"kg_triples": kg_triples}).build_interact_mat()

        # The interactions of each user with the entities of its items, divided by its degree
        assert interact.to_dense().tolist() == [[0.5, 0.5, 0, 0, 0], [0, 0, 1, 0, 0]]


if __name__ == "__main__":
    pytest.main()
