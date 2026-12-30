from types import SimpleNamespace
import pytest
import numpy as np
import psutil
import scipy.sparse as sp
import similaripy
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity

import torch

from elliot.dataset.modular_loaders.formats import EmbeddingPayload
from elliot.recommender.modules import BM25, TFIDF, AdversarialPerturbation, ItemFeatures, Similarity

from tests.recommender import (
    params_similarity_fail as p_sim,
    params_bm25_fail as p_bm25,
    params_perturbation_fail as p_pert
)

X = sp.random(20, 8, density=0.4, format="csr", dtype=np.float32, random_state=42)
Y = sp.random(6, 8, density=0.4, format="csr", dtype=np.float32, random_state=7)
# Sparse enough for the matrix products to keep the candidates sparse
X_sparse = sp.random(60, 400, density=0.02, format="csr", dtype=np.float32, random_state=5)
# With negative values, dropped as in similaripy
X_signed = X.copy()
X_signed.data = X_signed.data - 0.5

# Feature 0 is in every document, features 1 and 2 in one each
documents = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 2], [1, 0, 0]], dtype=np.float32))
idf = np.log(3 / np.array([3, 1, 1]))

# Haversine is only defined on two features
similarities = sorted(
    (Similarity.SUPPORTED_SIMILARITIES | Similarity.SUPPORTED_DISSIMILARITIES) - {"haversine"}
)


def compute(X, Y=None, **params):
    return Similarity(X, Y, **params).compute_similarity().toarray()


def similaripy_reference(X, Y=None, similarity="cosine"):
    """The whole similarity matrix computed by similaripy, as `Similarity` calls it."""
    Y = X.T.tocsr() if Y is None else Y.T.tocsr()
    kwargs = {"k": Y.shape[1], "format_output": "csr", "verbose": False}
    functions = {
        "cosine": lambda: similaripy.cosine(X, Y, **kwargs),
        "asym": lambda: similaripy.asymmetric_cosine(X, Y, alpha=0.3, **kwargs),
        "dot": lambda: similaripy.dot_product(X, Y, **kwargs),
        "jaccard": lambda: similaripy.jaccard(X, Y, binary=True, **kwargs),
        "dice": lambda: similaripy.dice(X, Y, binary=True, **kwargs),
        "tversky": lambda: similaripy.tversky(X, Y, alpha=0.4, beta=2.0, binary=True, **kwargs),
        "rp3beta": lambda: similaripy.rp3beta(X, Y, alpha=0.4, beta=2.0, binary=True, **kwargs),
    }
    return functions[similarity]().toarray()


def set_budget(monkeypatch, budget):
    """Make the memory budget, half the memory available, `budget` bytes."""
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=2 * budget))


class TestSimilarity:

    @pytest.mark.parametrize("similarity", similarities)
    @pytest.mark.parametrize("num_neighbors", [-1, 3])
    def test_excludes_self_similarity(self, similarity, num_neighbors):
        sim = compute(X, similarity=similarity, num_neighbors=num_neighbors)

        assert sim.shape == (20, 20)
        assert (np.diag(sim) == 0).all()

    @pytest.mark.parametrize("similarity", ["cosine", "euclidean"])
    @pytest.mark.parametrize("num_neighbors", [1, 5])
    def test_keeps_top_k_neighbors(self, similarity, num_neighbors):
        full = compute(X, similarity=similarity)
        top_k = compute(X, similarity=similarity, num_neighbors=num_neighbors)

        assert (np.count_nonzero(top_k, axis=1) <= num_neighbors).all()
        for full_row, row in zip(full, top_k):
            kept = np.sort(row[row > 0])
            assert np.allclose(kept, np.sort(full_row)[len(full_row) - len(kept):])

    def test_cosine_matches_sklearn(self):
        expected = cosine_similarity(X)
        np.fill_diagonal(expected, 0)

        assert np.allclose(compute(X), expected, atol=1e-5)

    @pytest.mark.parametrize("similarity", ["euclidean", "sqeuclidean"])
    @pytest.mark.parametrize("data", [X, X_sparse])
    @pytest.mark.parametrize("with_candidates", [False, True])
    def test_product_distances_match_sklearn(self, similarity, data, with_candidates):
        candidates = data[:6] if with_candidates else None
        expected = 1 / (1 + pairwise_distances(
            data.toarray(), None if candidates is None else candidates.toarray(), metric=similarity
        ))
        if not with_candidates:
            np.fill_diagonal(expected, 0)

        assert np.allclose(compute(data, candidates, similarity=similarity), expected, atol=1e-6)

    @pytest.mark.parametrize("similarity", ["euclidean", "manhattan", "correlation", "seuclidean"])
    def test_distance_matches_sklearn(self, similarity):
        expected = np.nan_to_num(1 / (1 + pairwise_distances(X.toarray(), metric=similarity)))
        np.fill_diagonal(expected, 0)

        assert np.allclose(compute(X, similarity=similarity), expected, atol=1e-5)

    @pytest.mark.parametrize("similarity", ["cosine", "euclidean"])
    def test_candidates_keep_self_similarity(self, similarity):
        sim = compute(X, Y, similarity=similarity)

        if similarity == "cosine":
            expected = cosine_similarity(X, Y)
        else:
            expected = 1 / (1 + pairwise_distances(X, Y, metric=similarity))

        assert sim.shape == (20, 6)
        assert np.allclose(sim, expected, atol=1e-5)

    def test_dense_input(self):
        assert np.allclose(compute(X.toarray()), compute(X))

    def test_neighbors_beyond_candidates_keep_all(self):
        assert Similarity(X, num_neighbors=19).num_neighbors == -1
        assert Similarity(X, Y, num_neighbors=6).num_neighbors == -1

    @pytest.mark.parametrize("similarity", similarities)
    @pytest.mark.parametrize("num_neighbors", [-1, 3])
    @pytest.mark.parametrize("candidates", [None, Y])
    def test_blocks_match_single_block(self, monkeypatch, similarity, num_neighbors, candidates):
        backend = Similarity(X, candidates, similarity=similarity, num_neighbors=num_neighbors)

        set_budget(monkeypatch, 2 ** 40)
        single = backend.compute_similarity().toarray()

        # Only room for the matrix itself: blocks of one row
        set_budget(monkeypatch, backend.estimate_bytes() + 1)
        blocks = backend.compute_similarity().toarray()

        assert np.allclose(blocks, single)

    @pytest.mark.parametrize("similarity", ["cosine", "asym", "dot", "jaccard", "dice", "tversky", "rp3beta"])
    def test_rows_without_entries_have_no_similarities(self, similarity):
        # Two rows without entries at the end, all in one block of similaripy
        X_tail = sp.vstack([X, sp.csr_matrix((2, 8), dtype=np.float32)]).tocsr()

        sim = compute(X_tail, similarity=similarity, num_neighbors=3)

        assert not sim[20:].any()
        assert np.allclose(sim[:20, :20], compute(X, similarity=similarity, num_neighbors=3))

    @pytest.mark.parametrize("similarity", ["cosine", "euclidean", "hamming"])
    @pytest.mark.parametrize("candidates", [None, Y])
    def test_rows_match_matrix(self, similarity, candidates):
        backend = Similarity(X, candidates, similarity=similarity, num_neighbors=3)
        rows = np.array([5, 0, 19, 5])

        assert np.allclose(backend.compute_rows(rows).toarray(), backend.compute_similarity()[rows].toarray())

    @pytest.mark.parametrize("similarity", sorted(Similarity.SUPPORTED_SIMILARITIES))
    @pytest.mark.parametrize("data", [X, X_sparse, X_signed])
    @pytest.mark.parametrize("with_candidates", [False, True])
    def test_products_match_similaripy(self, similarity, data, with_candidates):
        candidates = data[:6] if with_candidates else None
        expected = similaripy_reference(data, candidates, similarity)
        if not with_candidates:
            np.fill_diagonal(expected, 0)

        backend = Similarity(
            data, candidates, similarity=similarity, asymmetric_alpha=0.3, alpha=0.4, beta=2.0
        )

        assert np.allclose(backend.compute_similarity().toarray(), expected, atol=1e-5)

    def test_dense_candidates_only_when_dense_enough(self):
        assert Similarity(X)._dense_candidates
        assert not Similarity(X_sparse)._dense_candidates
        assert not Similarity(X, num_neighbors=3)._dense_candidates

    @pytest.mark.parametrize("similarity", ["cosine", "jaccard", "euclidean"])
    @pytest.mark.parametrize("num_neighbors", [-1, 3])
    def test_dense_rows_match_sparse_rows(self, similarity, num_neighbors):
        backend = Similarity(X, similarity=similarity, num_neighbors=num_neighbors)
        rows = np.array([5, 0, 19, 5])

        dense = backend.compute_rows(rows, dense=True)

        assert isinstance(dense, np.ndarray) and dense.dtype == np.float32
        assert np.allclose(dense, backend.compute_rows(rows).toarray())

    def test_estimate_counts_kept_neighbors(self):
        # The blocks and the matrix they are joined in
        backend = Similarity(X_sparse)
        assert backend.estimate_bytes() == 2 * 60 * 60 * 12

        backend = Similarity(X, num_neighbors=3)
        assert backend.estimate_bytes(5) == 2 * 5 * 3 * 12

    @pytest.mark.parametrize("budget, min_rows, expected", [
        (2 ** 40, 1, [1] * 20),         # 20 blocks
        (2 ** 40, 8, [8, 8, 4]),        # Blocks of at least `_min_block_rows` rows
        (None, 8, [1] * 20),            # Blocks as large as the budget allows
    ])
    def test_block_sizes(self, monkeypatch, budget, min_rows, expected):
        backend = Similarity(X, similarity="cosine", num_neighbors=3)
        backend._min_block_rows = min_rows
        set_budget(monkeypatch, backend.estimate_bytes() + 1 if budget is None else budget)

        sizes = []
        compute_block = backend._compute_block
        monkeypatch.setattr(backend, "_compute_block", lambda rows: sizes.append(len(rows)) or compute_block(rows))
        backend.compute_similarity()

        assert sizes == expected

    def test_estimate_counts_dense_candidates(self):
        sparse = Similarity(X, Y, similarity="manhattan").estimate_bytes()
        dense = Similarity(X, Y, similarity="hamming").estimate_bytes()
        products = Similarity(X, Y, similarity="cosine").estimate_bytes()

        assert dense - sparse == 6 * 8 * 8
        assert products == dense

    def test_fits_in_memory(self, monkeypatch):
        backend = Similarity(X)

        set_budget(monkeypatch, backend.estimate_bytes())
        assert backend.fits_in_memory()

        set_budget(monkeypatch, backend.estimate_bytes() - 1)
        assert not backend.fits_in_memory()

    def test_build_keeps_matrix_that_fits(self):
        backend = Similarity(X, num_neighbors=3)

        assert backend.build() is backend.matrix
        assert np.allclose(backend.matrix.toarray(), backend.compute_similarity().toarray())

    def test_build_leaves_rows_on_demand(self, monkeypatch):
        backend = Similarity(X, num_neighbors=3)
        set_budget(monkeypatch, backend.estimate_bytes() - 1)

        assert backend.build() is None and backend.matrix is None

    @pytest.mark.parametrize("fits", [True, False])
    @pytest.mark.parametrize("dense", [False, True])
    def test_get_rows(self, monkeypatch, fits, dense):
        backend = Similarity(X, Y, similarity="cosine")
        expected = backend.compute_similarity().toarray()[[5, 0, 19, 5]]
        set_budget(monkeypatch, backend.estimate_bytes() + (2 ** 20 if fits else -1))
        backend.build()

        rows = backend.get_rows(np.array([5, 0, 19, 5]), dense=dense)

        assert isinstance(rows, np.ndarray) == dense
        assert np.allclose(rows if dense else rows.toarray(), expected)

    def test_transposed_matrix(self):
        backend = Similarity(X, num_neighbors=3, transpose=True)
        backend.build()
        expected = backend.compute_similarity().toarray()

        assert np.allclose(backend.matrix.toarray(), expected.T)
        # Rows are still those of the similarity matrix
        assert np.allclose(backend.get_rows(np.array([2, 7])).toarray(), expected[[2, 7]])

    def test_transposed_matrix_counts_its_copy(self):
        rows = Similarity(X, num_neighbors=3).estimate_bytes()

        assert Similarity(X, num_neighbors=3, transpose=True).estimate_bytes() == rows * 3 // 2

    @pytest.mark.parametrize("num_neighbors", [-1, 3])
    def test_l1_normalized_rows(self, num_neighbors):
        raw = compute(X, similarity="cosine", num_neighbors=num_neighbors)
        sim = compute(X, similarity="cosine", num_neighbors=num_neighbors, l1_normalize=True)
        sums = raw.sum(axis=1, keepdims=True)

        assert np.allclose(sim * sums, raw, atol=1e-6)
        assert np.allclose(sim.sum(axis=1)[sums.ravel() > 0], 1)

    @pytest.mark.parametrize("left", [X, X_sparse[:, :8], sp.csr_matrix((0, 8), dtype=np.float32)])
    def test_matches_product(self, left):
        assert np.allclose(Similarity.sparse_dot(left, Y.T), (left @ Y.T).toarray())

    def test_splits_rows_among_threads(self):
        right = sp.random(8, 3000, density=0.3, format="csr", dtype=np.float32, random_state=3)
        product = Similarity.sparse_dot(X_sparse[:, :8], right)

        assert np.allclose(product, (X_sparse[:, :8] @ right).toarray())


class TestSimilarityFailures:

    @pytest.mark.parametrize("params", p_sim["invalid"])
    def test_invalid_similarity(self, params):
        with pytest.raises(ValueError):
            Similarity(X, **params)

    def test_mismatched_columns(self):
        with pytest.raises(ValueError):
            Similarity(X, Y[:, :5])

    def test_over_budget(self, monkeypatch):
        backend = Similarity(X)
        set_budget(monkeypatch, backend.estimate_bytes() - 1)

        with pytest.raises(MemoryError):
            backend.compute_similarity()

        # A few rows still fit
        assert backend.compute_rows([0, 1]).shape == (2, 20)

    def test_transposed_over_budget(self, monkeypatch):
        backend = Similarity(X, num_neighbors=3, transpose=True)
        set_budget(monkeypatch, backend.estimate_bytes() - 1)

        # Its rows cannot be computed on demand
        with pytest.raises(MemoryError):
            backend.build()
        assert backend.matrix is None


# 4 items with 3 features, read by rows through a loader
features = np.arange(12, dtype=np.float32).reshape(4, 3)
read_rows = []


def features_payload():
    read_rows.clear()
    return EmbeddingPayload(
        shape=features.shape,
        row_loader=lambda i: read_rows.append(i) or features[i],
        row_ids=list(range(4))
    )


class TestItemFeatures:

    @pytest.mark.parametrize("fits", [True, False])
    def test_features(self, monkeypatch, fits):
        set_budget(monkeypatch, features.nbytes + (0 if fits else -1))
        item_features = ItemFeatures(features_payload(), torch.device("cpu"))
        items = torch.tensor([[3, 1], [1, 0]])

        assert (item_features.matrix is not None) == fits
        assert torch.equal(item_features[items], torch.from_numpy(features[items.numpy()]))

    def test_reads_each_requested_item_once(self, monkeypatch):
        set_budget(monkeypatch, features.nbytes - 1)
        item_features = ItemFeatures(features_payload(), torch.device("cpu"))

        item_features[torch.tensor([3, 1, 3])]

        assert sorted(read_rows) == [1, 3]


class TestTfIdf:

    def test_weights(self):
        assert np.allclose(TFIDF().transform(documents).toarray(), documents.toarray() * idf)

    def test_drops_ubiquitous_features(self):
        weighted = TFIDF().transform(documents)

        assert weighted[:, 0].nnz == 0
        assert (weighted.data > 0).all()

    def test_l2_norm(self):
        norms = np.linalg.norm(TFIDF(l2_norm=True).transform(documents).toarray(), axis=1)

        assert np.allclose(norms[norms > 0], 1)


class TestBM25:

    @pytest.mark.parametrize("k1", [0.5, 1.2])
    @pytest.mark.parametrize("b", [0, 0.75, 1])
    def test_weights(self, k1, b):
        tf = documents.toarray()
        length = tf.sum(axis=1, keepdims=True)
        length_norm = (1 - b) + b * length / length.mean()
        expected = np.where(tf > 0, tf * (k1 + 1) / (tf + k1 * length_norm), 0) * idf

        assert np.allclose(BM25(k1=k1, b=b).transform(documents).toarray(), expected)

    def test_saturates_term_frequency(self):
        frequent = sp.csr_matrix(np.array([[100, 0], [0, 1]], dtype=np.float32))

        assert BM25(k1=1.2, b=0).transform(frequent).max() <= (1.2 + 1) * np.log(2)


class TestBM25Failures:

    @pytest.mark.parametrize("params", p_bm25["invalid"])
    def test_invalid_params(self, params):
        with pytest.raises(ValueError):
            BM25(**params)


# A loss linear in the perturbation of the rows 0, 1 and 3 of a table: its gradient,
# `weights`, does not depend on the perturbation
table = torch.zeros(5, 4)
weights = torch.tensor([[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0] * 4, [1.0, 1.0, 1.0, 1.0], [0.0] * 4])
rows_batches = [torch.tensor([0, 1]), torch.tensor([3])]


def linear_loss(deltas, rows):
    return (weights[rows] * (table[rows] + deltas[0][rows])).sum()


class TestAdversarialPerturbation:

    def test_fgsm_follows_the_gradient(self):
        delta, = AdversarialPerturbation(eps=0.5).fgsm([table], linear_loss, rows_batches)

        assert torch.allclose(delta, 0.5 * torch.nn.functional.normalize(weights, dim=-1))

    def test_rows_without_gradient_stay_unperturbed(self):
        delta, = AdversarialPerturbation(eps=0.5).fgsm([table], linear_loss, rows_batches)

        assert torch.allclose(delta.norm(dim=-1), torch.tensor([0.5, 0.5, 0.0, 0.5, 0.0]))

    def test_gradient_sums_the_batches(self):
        perturbation = AdversarialPerturbation(eps=0.5)
        deltas = [torch.zeros_like(table)]

        split = perturbation.gradient(deltas, linear_loss, rows_batches)[0]
        whole = perturbation.gradient(deltas, linear_loss, [torch.tensor([0, 1, 3])])[0]

        assert torch.allclose(split, whole)
        assert torch.allclose(split, weights)

    def test_gradient_without_grad_mode(self):
        with torch.no_grad():
            grad, = AdversarialPerturbation(eps=0.5).gradient([torch.zeros_like(table)], linear_loss, rows_batches)

        assert torch.allclose(grad, weights)

    @pytest.mark.parametrize("nb_iter", [1, 3, 10])
    def test_msap_within_budget(self, nb_iter):
        delta, = AdversarialPerturbation(eps=0.5, nb_iter=nb_iter).msap([table], linear_loss, rows_batches)

        assert (delta.norm(dim=-1) <= 0.5 + 1e-6).all()

    def test_msap_reaches_fgsm_along_a_constant_gradient(self):
        perturbation = AdversarialPerturbation(eps=0.5, nb_iter=4)

        msap, = perturbation.msap([table], linear_loss, rows_batches)
        fgsm, = perturbation.fgsm([table], linear_loss, rows_batches)

        assert torch.allclose(msap, fgsm, atol=1e-6)

    def test_msap_steps(self):
        # Steps too short to reach the budget: their norms add up
        delta, = AdversarialPerturbation(eps=0.5, eps_iter=0.1, nb_iter=3).msap([table], linear_loss, rows_batches)

        assert torch.allclose(delta.norm(dim=-1), torch.tensor([0.3, 0.3, 0.0, 0.3, 0.0]))

    def test_default_eps_iter(self):
        assert AdversarialPerturbation(eps=0.4, nb_iter=10).eps_iter == pytest.approx(0.1)

    def test_project_keeps_short_rows(self):
        delta = torch.tensor([[0.3, 0.4], [3.0, 4.0], [0.0, 0.0]])

        projected = AdversarialPerturbation(eps=1.0).project(delta)

        assert torch.allclose(projected, torch.tensor([[0.3, 0.4], [0.6, 0.8], [0.0, 0.0]]))

    def test_pairwise_batches(self):
        train = sp.random(30, 12, density=0.3, format="csr", random_state=3)
        train.data[:] = 1
        # A user who rated every item has no triple
        train = sp.vstack([train, sp.csr_matrix(np.ones((1, 12)))]).tocsr()

        batches = AdversarialPerturbation.pairwise_batches(train, 16, torch.Generator().manual_seed(0))
        users, pos, neg = (np.array(torch.cat(t)) for t in zip(*batches))

        assert all(len(b[0]) <= 16 for b in batches)
        assert sorted(zip(users, pos)) == sorted(zip(*train[:30].nonzero()))
        assert (np.asarray(train[users, neg]).ravel() == 0).all()


class TestAdversarialPerturbationFailures:

    @pytest.mark.parametrize("params", p_pert["invalid"])
    def test_invalid_params(self, params):
        with pytest.raises(ValueError):
            AdversarialPerturbation(**params)
