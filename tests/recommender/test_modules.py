from types import SimpleNamespace
import pytest
import numpy as np
import scipy.sparse as sp
import similaripy
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity

from elliot.recommender import modules
from elliot.recommender.modules import BM25, TFIDF, Similarity

from tests.recommender import params_similarity_fail as p_sim, params_bm25_fail as p_bm25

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
    monkeypatch.setattr(Similarity, "memory_budget", lambda self: budget)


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

    def test_memory_budget_is_half_available(self, monkeypatch):
        monkeypatch.setattr(modules.psutil, "virtual_memory", lambda: SimpleNamespace(available=1001))

        assert Similarity(X).memory_budget() == 500

    def test_fits_in_memory(self, monkeypatch):
        backend = Similarity(X)

        set_budget(monkeypatch, backend.estimate_bytes())
        assert backend.fits_in_memory()

        set_budget(monkeypatch, backend.estimate_bytes() - 1)
        assert not backend.fits_in_memory()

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
