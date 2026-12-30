from typing import Any, Callable, List, Optional, Sequence, Tuple, Union
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
import os
import numpy as np
import scipy.sparse as sp
import similaripy as sim
import torch
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize
from torch import Tensor
from torch.nn import functional as F
from torch_geometric import EdgeIndex
from tqdm import tqdm

from elliot.dataset.modular_loaders.formats import EmbeddingPayload
from elliot.utils import format_bytes, logging, memory_budget, require_memory


class LazyRows:
    """A matrix kept whole in memory if it fits in the memory budget
    (`memory_budget`), its rows computed (or read) when requested otherwise,
    so that the models using it never deal with memory: they call `build()`
    once, then request rows. A matrix whose rows cannot be computed on demand
    (`by_rows` False) must fit.

    Subclasses estimate its size (`estimate_bytes`), compute it whole
    (`compute_matrix`), describe it (`description`) and give its rows.

    As an attribute of a numpy model listed in `params_to_save`, the matrix
    built (`matrix`, None if computed on demand) is saved and restored.
    """

    matrix = None
    by_rows = True

    @property
    def description(self) -> str:
        """What the matrix is, for the logs and the errors."""
        return self.__class__.__name__

    def estimate_bytes(self, num_rows: Optional[int] = None) -> int:
        """Estimate the memory needed to keep some rows of the matrix.

        Args:
            num_rows (Optional[int]): The rows. Defaults to None, all of them.

        Returns:
            int: The estimated bytes.
        """
        raise NotImplementedError()

    def compute_matrix(self) -> Any:
        """Compute the whole matrix, as `matrix` keeps it.

        Returns:
            Any: The matrix.
        """
        raise NotImplementedError()

    def fits_in_memory(self) -> bool:
        """Whether the whole matrix fits in the memory budget.

        Returns:
            bool: True if `build` keeps the whole matrix.
        """
        return self.estimate_bytes() <= memory_budget()

    def build(self) -> Any:
        """Keep the whole matrix in memory if it fits, otherwise leave its rows
        to be computed when requested.

        Returns:
            Any: The matrix, None if its rows are computed on demand.

        Raises:
            MemoryError: If the matrix does not fit and its rows cannot be
                computed on demand.
        """
        self.matrix = None
        if not self.by_rows:
            require_memory(self.estimate_bytes(), self.description)
        elif not self.fits_in_memory():
            logging.get_logger(self.__class__.__name__).info(
                f"{self.description} does not fit in memory: computing its rows when requested",
                extra={
                    "context": {
                        "estimated": format_bytes(self.estimate_bytes()), 
                        "budget": format_bytes(memory_budget())
                    }
                }
            )
            return None
        self.matrix = self.compute_matrix()
        return self.matrix


class Similarity(LazyRows):
    """Similarity between the rows of `X` and those of `Y`: a similarity, or a
    distance `d` mapped to the similarity `1 / (1 + d)`. Without `Y` the rows
    of `X` are compared with each other, and a row is never its own neighbor.

    Models call `build()` (see `LazyRows`), then request rows with `get_rows`:
    the whole matrix is kept only if it fits in memory, its rows are computed
    when requested otherwise. A transposed matrix (`transpose`) must fit.

    Args:
        X (Union[np.ndarray, sp.spmatrix]): The rows to find the neighbors of.
        Y (Optional[Union[np.ndarray, sp.spmatrix]]): The candidate neighbors, one
            per row. Defaults to None, the rows of `X`.
        similarity (str): The similarity or distance to use. Defaults to "cosine".
        num_neighbors (int): Neighbors kept per row, -1 to keep them all.
            Defaults to -1.
        asymmetric_alpha (float): Alpha of the asymmetric cosine. Defaults to 0.5.
        alpha (float): Alpha of tversky and rp3beta. Defaults to 1.0.
        beta (float): Beta of tversky and rp3beta. Defaults to 1.0.
        l1_normalize (bool): Whether each row is divided by the sum of its
            values. Defaults to False.
        transpose (bool): Whether the matrix is kept transposed, the neighbors
            of row `i` of `X` in its column `i` (e.g. to multiply profiles by it).
            Its rows cannot be computed on demand. Defaults to False.
        verbose (bool): Whether `compute_similarity` shows its progress.
            Defaults to True.

    Raises:
        ValueError: If `similarity` is not supported, or `X` and `Y` have a
            different number of columns.
    """

    SUPPORTED_SIMILARITIES = {"cosine", "dot", "asym", "jaccard", "dice", "tversky", "rp3beta"}
    SUPPORTED_DISSIMILARITIES = {
        "euclidean", "manhattan", "haversine", "cityblock", "l1", "l2",
        "braycurtis", "canberra", "chebyshev", "correlation", "hamming",
        "minkowski", "rogerstanimoto", "russellrao", "seuclidean",
        "sokalsneath", "sqeuclidean", "yule"
    }

    def __init__(
        self,
        X: Union[np.ndarray, sp.spmatrix],
        Y: Optional[Union[np.ndarray, sp.spmatrix]] = None,
        similarity: str = "cosine",
        num_neighbors: int = -1,
        asymmetric_alpha: float = 0.5,
        alpha: float = 1.0,
        beta: float = 1.0,
        l1_normalize: bool = False,
        transpose: bool = False,
        verbose: bool = True
    ):
        supported = self.SUPPORTED_SIMILARITIES | self.SUPPORTED_DISSIMILARITIES
        if similarity not in supported:
            raise ValueError(f"Similarity '{similarity}' not recognized. Allowed values: {sorted(supported)}.")
        if Y is not None and Y.shape[1] != X.shape[1]:
            raise ValueError(f"X and Y must have the same number of columns, got {X.shape[1]} and {Y.shape[1]}.")

        # What is computed
        self.X, self.Y = X, Y
        self.similarity = similarity
        self.asymmetric_alpha = asymmetric_alpha
        self.alpha = alpha
        self.beta = beta
        self.l1_normalize = l1_normalize
        self.transpose = transpose
        self.by_rows = not transpose
        self.verbose = verbose
        self.exclude_self = Y is None
        self.shape = (X.shape[0], X.shape[0] if Y is None else Y.shape[0])
        max_neighbors = self.shape[1] - self.exclude_self
        self.num_neighbors = num_neighbors if -1 < num_neighbors < max_neighbors else -1

        # How it is computed
        self._backend, self._dense_candidates = self._choose_backend()
        self._num_blocks = 20         # About 20 blocks: larger ones are not faster,
        self._min_block_rows = 1024   # they only raise the memory peak

    # Computation

    def get_rows(self, rows: np.ndarray, dense: bool = False) -> Union[np.ndarray, sp.csr_matrix]:
        """Some rows of the similarity matrix: from the matrix kept by `build`,
        or computed now if it was not kept (or is kept transposed).

        Args:
            rows (np.ndarray): The rows of `X`, in any order and possibly repeated.
            dense (bool): Whether to return a dense array. Defaults to False.

        Returns:
            Union[np.ndarray, sp.csr_matrix]: The `(len(rows), len(Y))` similarity
                matrix, row `i` holding the neighbors of row `rows[i]` of `X`.
        """
        if self.matrix is None or self.transpose:
            return self.compute_rows(rows, dense=dense)
        w_mat = self.matrix[np.asarray(rows)]
        return w_mat.toarray() if dense and sp.issparse(w_mat) else w_mat

    def compute_matrix(self) -> sp.csr_matrix:
        """Compute the whole similarity matrix, transposed if `transpose`.

        Returns:
            sp.csr_matrix: The `(len(X), len(Y))` similarity matrix, or its transpose.
        """
        w_mat = self.compute_similarity()
        return w_mat.T.tocsr() if self.transpose else w_mat

    def compute_similarity(self) -> sp.csr_matrix:
        """Compute the whole similarity matrix.

        Returns:
            sp.csr_matrix: The `(len(X), len(Y))` similarity matrix, row `i`
                holding the neighbors of row `i` of `X`.

        Raises:
            MemoryError: If the matrix does not fit in the memory budget.
        """
        return self.compute_rows(np.arange(self.shape[0]), progress=self.verbose)

    def compute_rows(
        self, rows: np.ndarray, dense: bool = False, progress: bool = False
    ) -> Union[np.ndarray, sp.csr_matrix]:
        """Compute some rows of the similarity matrix, block by block.

        Args:
            rows (np.ndarray): The rows of `X`, in any order and possibly repeated.
            dense (bool): Whether to return a dense array. Defaults to False.
            progress (bool): Whether to show the progress. Defaults to False.

        Returns:
            Union[np.ndarray, sp.csr_matrix]: The `(len(rows), len(Y))` similarity
                matrix, row `i` holding the neighbors of row `rows[i]` of `X`.

        Raises:
            MemoryError: If the rows do not fit in the memory budget.
        """
        rows = np.asarray(rows)
        unique, inverse = np.unique(rows, return_inverse=True)
        size = self._block_size(len(unique))

        empty = np.zeros((0, self.shape[1]), dtype=np.float32)
        blocks = [empty if dense else sp.csr_matrix(empty)]  # Joined even if `rows` is empty
        for start in tqdm(range(0, len(unique), size), desc="Computing similarities", disable=not progress):
            block = self._compute_block(unique[start:start + size])
            if dense and sp.issparse(block):
                block = block.toarray()
            elif not dense and not sp.issparse(block):
                block = sp.csr_matrix(block)
            if self.l1_normalize:
                block = normalize(block, norm="l1", axis=1)
            blocks.append(block)

        w_mat = np.vstack(blocks) if dense else sp.vstack(blocks, format="csr")
        return w_mat if np.array_equal(unique, rows) else w_mat[inverse.ravel()]

    def _compute_block(self, rows: np.ndarray) -> Union[np.ndarray, sp.csr_matrix]:
        """Compute a block of rows with the backend, without the self-similarities
        if excluded, keeping the top-k of each row if `num_neighbors` is set.

        Args:
            rows (np.ndarray): The rows of `X` in the block, sorted and unique.

        Returns:
            Union[np.ndarray, sp.csr_matrix]: The `(len(rows), len(Y))` similarities:
                sparse with the top-k, dense with every neighbor.
        """
        if self._backend == "similaripy":
            return self._similaripy_block(rows)

        w_mat = self._products_block(rows) if self._backend == "products" else self._sklearn_block(rows)
        if self.exclude_self:
            w_mat[np.arange(len(rows)), rows] = 0
        return w_mat if self.num_neighbors == -1 else self._top_k(w_mat, self.num_neighbors)

    # Memory

    @property
    def description(self) -> str:
        return f"The {self.shape[0]} x {self.shape[1]} '{self.similarity}' similarity matrix"

    def estimate_bytes(self, num_rows: Optional[int] = None) -> int:
        """Estimate the memory needed to keep some rows of the matrix: the rows
        themselves, twice (the blocks and the matrix they are joined in; three
        times when the whole matrix is transposed), each similarity as a float32
        value and two int32 indices, plus the candidate neighbors in float64,
        if made dense.

        Args:
            num_rows (Optional[int]): The rows to compute. Defaults to None, all of them.

        Returns:
            int: The estimated bytes.
        """
        copies = 3 if num_rows is None and self.transpose else 2
        num_rows = self.shape[0] if num_rows is None else num_rows
        kept = self.shape[1] if self.num_neighbors == -1 else self.num_neighbors
        candidates = self.shape[1] * self.X.shape[1] * 8 if self._dense_candidates else 0
        return copies * num_rows * kept * 12 + candidates

    def _block_size(self, num_rows: int) -> int:
        """Choose the rows of a block: about `_num_blocks` blocks, of at least
        `_min_block_rows` rows, but no more rows than the budget left by the
        result allows to compute at once.

        Args:
            num_rows (int): The rows to compute.

        Returns:
            int: The rows of a block.

        Raises:
            MemoryError: If the rows do not fit in the memory budget.
        """
        needed = self.estimate_bytes(num_rows)
        budget = require_memory(
            needed, f"{num_rows} rows of {self.description[0].lower()}{self.description[1:]}",
            hint="keep fewer neighbors, or compute fewer rows at a time"
        )

        # The bytes of a row while it is computed: 
        if self._backend == "similaripy":
            # similaripy's output and its CSR copy
            row_bytes = 2 * self.num_neighbors * 12
        else:
            # or, for each candidate, the value (float64 for sklearn and the euclidean distances) 
            # and a float32 temporary, plus the row of `X` made dense, if the candidates are
            value_bytes = 8 if self._backend == "sklearn" or self._is_euclidean() else 4
            row_bytes = self.shape[1] * (value_bytes + 4) + self.X.shape[1] * 8 * self._dense_candidates

        fitting_rows = max(1, (budget - needed) // row_bytes)
        return min(fitting_rows, max(self._min_block_rows, -(-num_rows // self._num_blocks)))

    # Backends

    def _choose_backend(self) -> Tuple[str, bool]:
        """Choose the backend, and whether it reads the candidate neighbors dense:
        sklearn needs them dense for most distances, while the matrix products
        are faster on BLAS when they are dense enough (5% of non-zeros).

        Returns:
            Tuple[str, bool]: The backend ("similaripy", "products" or "sklearn"),
                and whether the candidates are made dense.
        """
        if self.similarity in self.SUPPORTED_SIMILARITIES and self.num_neighbors > -1:
            return "similaripy", False
        if self.similarity in self.SUPPORTED_SIMILARITIES or self._is_euclidean():
            Y = self.X if self.Y is None else self.Y
            density = Y.nnz / max(1, Y.shape[0] * Y.shape[1]) if sp.issparse(Y) else 1.0
            return "products", density >= 0.05
        return "sklearn", self.similarity not in {"manhattan", "cityblock", "l1"}

    @cached_property
    def _operands(self) -> Tuple[Any, Any, dict]:
        """Prepare, on the first computation, the inputs as the backend reads
        them, and the terms of the formula, computed once on the whole input.

        Returns:
            Tuple[Any, Any, dict]: `X`, the candidates and the terms. For sklearn,
                float32 inputs, and the per-feature variance `V` for seuclidean.
                Otherwise CSR inputs, float32 (float64 for the euclidean distances,
                as sklearn), the candidates transposed; for the matrix products,
                binary for the binary similarities (as similaripy), with the
                squared norms `x` and `y` and the popularity of the candidates.
        """
        if self._backend == "sklearn":
            X = self.X.astype(np.float32)
            X = X.tocsr() if sp.issparse(X) else X
            Y = X if self.Y is None else self.Y.astype(np.float32)
            terms = (
                {"V": self._variance(X if self.Y is None else sp.vstack([X, Y]))}
                if self.similarity == "seuclidean" else {}
            )
            if self._dense_candidates and sp.issparse(Y):
                Y = Y.toarray()
            return X, Y, terms

        dtype = np.float64 if self._is_euclidean() else np.float32
        X = sp.csr_matrix(self.X, dtype=dtype)
        Y = (X if self.Y is None else sp.csr_matrix(self.Y, dtype=dtype)).T.tocsr()
        if self._backend == "similaripy":
            return X, Y, {}

        terms = {"popularity": np.ravel(Y.sum(axis=0))}
        if self.similarity in {"jaccard", "dice", "tversky", "rp3beta"}:
            X, Y = (X != 0).astype(dtype), (Y != 0).astype(dtype)
        terms["x"] = np.ravel(X.multiply(X).sum(axis=1))
        terms["y"] = np.ravel(Y.multiply(Y).sum(axis=0))
        return X, Y.toarray() if self._dense_candidates else Y, terms

    def _similaripy_block(self, rows: np.ndarray) -> sp.csr_matrix:
        """Compute a block of the top-k of a similarity with similaripy, which
        filters out the self-similarities.

        Args:
            rows (np.ndarray): The rows of `X` in the block, sorted and unique.

        Returns:
            sp.csr_matrix: The `(len(rows), len(Y))` top-k similarities.
        """
        X, Y, _ = self._operands
        X = X[rows]

        # Rows without entries have no similarities, and similaripy cannot take them
        # (its row sums assume there are none): it computes only the others
        filled = np.flatnonzero(np.diff(X.indptr))
        if not len(filled):
            return sp.csr_matrix((len(rows), self.shape[1]), dtype=np.float32)
        if len(filled) < len(rows):
            # One row of the block for each row computed, the others empty
            expand = sp.csr_matrix(
                (np.ones(len(filled), dtype=np.float32), (filled, np.arange(len(filled)))),
                shape=(len(rows), len(filled))
            )
            return (expand @ self._similaripy_block(rows[filled])).tocsr()

        kwargs = {"k": self.num_neighbors, "format_output": "csr", "verbose": False}
        if self.exclude_self:
            ones = np.ones(len(rows), dtype=np.float32)
            kwargs["filter_cols"] = sp.csr_matrix(
                (ones, (np.arange(len(rows)), rows)), shape=(len(rows), self.shape[1])
            )

        match self.similarity:
            case "cosine":
                w_mat = sim.cosine(X, Y, **kwargs)
            case "asym":
                w_mat = sim.asymmetric_cosine(X, Y, alpha=self.asymmetric_alpha, **kwargs)
            case "dot":
                w_mat = sim.dot_product(X, Y, **kwargs)
            case "jaccard":
                w_mat = sim.jaccard(X, Y, binary=True, **kwargs)
            case "dice":
                w_mat = sim.dice(X, Y, binary=True, **kwargs)
            case "tversky":
                w_mat = sim.tversky(X, Y, alpha=self.alpha, beta=self.beta, binary=True, **kwargs)
            case "rp3beta":
                w_mat = sim.rp3beta(X, Y, alpha=self.alpha, beta=self.beta, binary=True, **kwargs)

        w_mat.eliminate_zeros()
        return w_mat

    def _products_block(self, rows: np.ndarray) -> np.ndarray:
        """Compute a block from the products `xy` of the rows of `X` with the
        candidates (on BLAS if these are dense, on every core otherwise), and
        the squared norms `x` and `y`: the similarities with the formulas of
        similaripy (negative ones count as none), the euclidean distances as
        sklearn does.

        Args:
            rows (np.ndarray): The rows of `X` in the block, sorted and unique.

        Returns:
            np.ndarray: The `(len(rows), len(Y))` float32 similarities.
        """
        X, Y, terms = self._operands
        X = X[rows]
        xy = X.toarray() @ Y if self._dense_candidates else self.sparse_dot(X, Y)
        x, y = terms["x"][rows][:, None], terms["y"][None, :]

        if self._is_euclidean():
            # `x + y - 2xy`, in place on every core
            distances = torch.from_numpy(xy).mul_(-2).add_(torch.from_numpy(x)).add_(torch.from_numpy(y)).clamp_(min=0)
            if self.similarity != "sqeuclidean":
                distances.sqrt_()
            return distances.add_(1).reciprocal_().float().numpy()

        match self.similarity:
            case "cosine":
                xy *= self._inverse(np.sqrt(x))
                xy *= self._inverse(np.sqrt(y))
            case "asym":
                xy *= self._inverse(x ** self.asymmetric_alpha)
                xy *= self._inverse(y ** (1 - self.asymmetric_alpha))
            case "jaccard":
                xy *= self._inverse(x + y - xy)
            case "dice":
                xy *= self._inverse((x + y) / 2)
            case "tversky":
                xy *= self._inverse(self.alpha * (x - xy) + self.beta * (y - xy) + xy)
            case "rp3beta":
                xy *= self._inverse(terms["popularity"][None, :] ** self.beta)
        return np.maximum(xy, 0, out=xy)

    def _sklearn_block(self, rows: np.ndarray) -> np.ndarray:
        """Compute a block of a distance with sklearn. Undefined distances (e.g.
        between constant rows) count as no similarity.

        Args:
            rows (np.ndarray): The rows of `X` in the block, sorted and unique.

        Returns:
            np.ndarray: The `(len(rows), len(Y))` float32 similarities.
        """
        X, Y, terms = self._operands
        X = X[rows]
        X = X.toarray() if self._dense_candidates and sp.issparse(X) else X
        distances = pairwise_distances(X, Y, metric=self.similarity, **terms)
        return np.nan_to_num(1 / (1 + distances), nan=0.0).astype(np.float32)

    # Helpers

    @staticmethod
    def sparse_dot(a: sp.spmatrix, b: sp.spmatrix) -> np.ndarray:
        """Compute the product of two sparse matrices as a dense array, on every
        core: scipy releases the GIL, so the rows of `a` are split among threads,
        in pieces of about `2 ** 20` values of the product, which keeps the
        sparse copy each piece goes through small.

        Args:
            a (sp.spmatrix): The left matrix.
            b (sp.spmatrix): The right matrix.

        Returns:
            np.ndarray: The `(a.shape[0], b.shape[1])` product.
        """
        num_threads = os.cpu_count() or 1
        a, b = sp.csr_matrix(a), sp.csr_matrix(b)
        out = np.zeros((a.shape[0], b.shape[1]), dtype=np.result_type(a.dtype, b.dtype))
        piece = max(1, min(-(-a.shape[0] // num_threads), 2 ** 20 // max(1, b.shape[1])))

        def multiply(start: int):
            (a[start:start + piece] @ b).toarray(out=out[start:start + piece])

        with ThreadPoolExecutor(num_threads) as pool:
            list(pool.map(multiply, range(0, a.shape[0], piece)))
        return out

    def _is_euclidean(self) -> bool:
        """Whether the measure is a euclidean distance, computed from matrix
        products in float64, as sklearn does (`x + y - 2xy` loses precision
        in float32).

        Returns:
            bool: True for "euclidean", "l2" and "sqeuclidean".
        """
        return self.similarity in {"euclidean", "l2", "sqeuclidean"}

    @staticmethod
    def _top_k(w_mat: np.ndarray, k: int) -> sp.csr_matrix:
        """Keep the top-k of each row of a dense matrix, selected on every core
        (`torch.topk` only allocates the top-k).

        Args:
            w_mat (np.ndarray): The matrix.
            k (int): The values kept in each row.

        Returns:
            sp.csr_matrix: The top-k of each row, without the zeros.
        """
        values, top = torch.topk(torch.from_numpy(w_mat), k, dim=1, sorted=False)
        indptr = np.arange(0, w_mat.shape[0] * k + 1, k)
        w_top = sp.csr_matrix((values.numpy().ravel(), top.numpy().ravel(), indptr), shape=w_mat.shape)
        w_top.eliminate_zeros()
        w_top.sort_indices()
        return w_top

    @staticmethod
    def _inverse(values: np.ndarray) -> np.ndarray:
        """Compute `1 / values`, with 0 where a value is not positive.

        Args:
            values (np.ndarray): The values.

        Returns:
            np.ndarray: The float32 inverses.
        """
        values = np.asarray(values, dtype=np.float32)
        return np.divide(1, values, out=np.zeros_like(values), where=values > 0)

    @staticmethod
    def _variance(matrix: Union[np.ndarray, sp.spmatrix]) -> np.ndarray:
        """Compute the sample variance of each column, without densifying a
        sparse matrix.

        Args:
            matrix (Union[np.ndarray, sp.spmatrix]): The matrix.

        Returns:
            np.ndarray: The `(matrix.shape[1],)` variances.
        """
        if not sp.issparse(matrix):
            return np.var(matrix, axis=0, ddof=1, dtype=np.float64)
        n = matrix.shape[0]
        mean = np.ravel(matrix.mean(axis=0, dtype=np.float64))
        mean_sq = np.ravel(matrix.multiply(matrix).mean(axis=0, dtype=np.float64))
        return (mean_sq - mean ** 2) * n / (n - 1)


class ItemFeatures(LazyRows):
    """The feature vectors of the items (e.g. the visual features), from an
    `EmbeddingPayload` in the fold's private view: kept on the device if they fit
    in the memory budget (see `LazyRows`), read row by row from the payload
    otherwise (e.g. a memory-mapped one), only for the items requested.

    Args:
        payload (EmbeddingPayload): The features, one row per private item.
        device (torch.device): The device the features are returned on.
    """

    def __init__(self, payload: EmbeddingPayload, device: torch.device):
        self._payload = payload
        self._device = device
        self.row_shape = tuple(payload.shape[1:])
        self.build()

    @property
    def description(self) -> str:
        return f"The {(self._payload.shape[0], *self.row_shape)} item features"

    def estimate_bytes(self, num_rows: Optional[int] = None) -> int:
        """The float32 features of some items.

        Args:
            num_rows (Optional[int]): The items. Defaults to None, all of them.

        Returns:
            int: The bytes.
        """
        num_rows = self._payload.shape[0] if num_rows is None else num_rows
        return num_rows * int(np.prod(self.row_shape)) * 4

    def compute_matrix(self) -> Tensor:
        """Read every feature vector.

        Returns:
            Tensor: The float32 features on the device, one row per item.
        """
        return self._payload.to_tensor(device=self._device)

    def __getitem__(self, items: Tensor) -> Tensor:
        """The features of some items.

        Args:
            items (Tensor): Private item indices, of any shape.

        Returns:
            Tensor: The float32 features, shape `(*items.shape, *row_shape)`.
        """
        if self.matrix is not None:
            return self.matrix[items.to(self._device)]

        # Each distinct item is read once
        unique, inverse = torch.unique(items.cpu(), return_inverse=True)
        rows = self._payload.read_rows(unique.tolist())
        return torch.as_tensor(rows, dtype=torch.float32, device=self._device)[inverse.to(self._device)]


class TermWeighting:
    """Term weighting of a matrix with one document per row. The base class
    leaves the terms unweighted.
    """

    @staticmethod
    def from_name(name: str) -> "TermWeighting":
        """Build a term weighting, with its default parameters, by name.

        Args:
            name (str): One of "none", "tfidf" and "bm25".

        Returns:
            TermWeighting: The term weighting.

        Raises:
            ValueError: If `name` is not supported.
        """
        weightings = {"none": TermWeighting, "tfidf": TFIDF, "bm25": BM25}
        if name not in weightings:
            raise ValueError(
                f"Weighting '{name}' not recognized. Allowed values: {sorted(weightings)}."
            )
        return weightings[name]()

    @staticmethod
    def idf(matrix: sp.coo_matrix) -> np.ndarray:
        """Compute the inverse document frequency `log(N / df)` of each term.

        Args:
            matrix (sp.coo_matrix): The term frequencies, one document per row,
                without explicit zeros.

        Returns:
            np.ndarray: The `(matrix.shape[1],)` idf, `log(N)` for the terms in
                no document.
        """
        df = np.bincount(matrix.col, minlength=matrix.shape[1])
        return np.log(matrix.shape[0] / np.maximum(df, 1))

    def transform(self, matrix: sp.spmatrix) -> sp.csr_matrix:
        """Weight the terms of `matrix`.

        Args:
            matrix (sp.spmatrix): The term frequencies, one document per row.

        Returns:
            sp.csr_matrix: The weighted matrix.
        """
        matrix = sp.csr_matrix(matrix, dtype=np.float32, copy=True)
        matrix.eliminate_zeros()
        return matrix


class TFIDF(TermWeighting):
    """TF-IDF term weighting, `tf * log(N / df)`.

    Args:
        l2_norm (bool): Whether to L2-normalize each row. Defaults to False.
    """

    def __init__(self, l2_norm: bool = False):
        self.l2_norm = l2_norm

    def transform(self, matrix: sp.spmatrix) -> sp.csr_matrix:
        """Weight the terms of `matrix` by TF-IDF.

        Args:
            matrix (sp.spmatrix): The term frequencies, one document per row.

        Returns:
            sp.csr_matrix: The weighted matrix, L2-normalized by row if `l2_norm`.
        """
        matrix = super().transform(matrix).tocoo()
        matrix.data = matrix.data * self.idf(matrix)[matrix.col]

        matrix = matrix.tocsr()
        matrix.eliminate_zeros()
        return normalize(matrix) if self.l2_norm else matrix


class BM25(TermWeighting):
    """Okapi BM25 term weighting, with the same idf as `TFIDF`.

    Args:
        k1 (float): Term frequency saturation. Defaults to 1.2.
        b (float): Document length normalization. Defaults to 0.75.

    Raises:
        ValueError: If `k1` is not positive or `b` is not in [0, 1].
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        if k1 <= 0:
            raise ValueError(f"k1 must be positive, got {k1}.")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be in [0, 1], got {b}.")

        self.k1 = k1
        self.b = b

    def transform(self, matrix: sp.spmatrix) -> sp.csr_matrix:
        """Weight the terms of `matrix` by BM25: the term frequencies saturate
        with `k1` and are normalized by the document length with `b`.

        Args:
            matrix (sp.spmatrix): The term frequencies, one document per row.

        Returns:
            sp.csr_matrix: The weighted matrix.
        """
        matrix = super().transform(matrix).tocoo()

        length = np.ravel(matrix.sum(axis=1))
        length_norm = (1 - self.b) + self.b * length / (length.mean() or 1.0)

        tf = matrix.data * (self.k1 + 1) / (matrix.data + self.k1 * length_norm[matrix.row])
        matrix.data = tf * self.idf(matrix)[matrix.col]

        matrix = matrix.tocsr()
        matrix.eliminate_zeros()
        return matrix


class SparseAdjacency:
    """A sparse adjacency matrix backed by a `torch_geometric.EdgeIndex`.

    Exposes the subset of the `torch_sparse.SparseTensor` interface that the
    graph recommenders need (`matmul`, `coo`, `sum`, `set_value`, `to`),
    without depending on `torch_sparse` - a package only distributed through
    PyG's own wheel index - since `EdgeIndex` ships with `torch_geometric` on
    PyPI and is measurably faster on both CPU and GPU.

    Args:
        row (Tensor): Row indices of the non-zero entries.
        col (Tensor): Column indices of the non-zero entries.
        size (Tuple[int, int]): Shape of the matrix.
        value (Optional[Tensor]): Values of the non-zero entries. When omitted
            the matrix is unweighted and every entry is 1.
        is_sorted (bool): Whether the entries are already sorted by row and
            then by column. `EdgeIndex.matmul` requires that ordering, so
            leave this False unless the caller already sorted them.
    """

    def __init__(
        self,
        row: Tensor,
        col: Tensor,
        size: Tuple[int, int],
        value: Optional[Tensor] = None,
        is_sorted: bool = False,
    ):
        if value is None:
            value = torch.ones(row.numel(), dtype=torch.get_default_dtype(), device=row.device)

        if not is_sorted:
            order = torch.argsort(row * size[1] + col)
            row, col, value = row[order], col[order], value[order]

        self._row = row
        self._col = col
        self._value = value
        self._size = size
        self._edge_index = EdgeIndex(
            torch.stack([row, col]), sparse_size=size, sort_order="row"
        )

    def matmul(self, other: Tensor, reduce: str = "sum") -> Tensor:
        """Multiplies this matrix by a dense matrix.

        Args:
            other (Tensor): The dense right-hand side.
            reduce (str): The reduction to apply.

        Returns:
            Tensor: The product.
        """
        return self._edge_index.matmul(other, input_value=self._value, reduce=reduce)

    def coo(self) -> Tuple[Tensor, Tensor, Tensor]:
        """Returns the matrix in coordinate form.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Rows, columns and values.
        """
        return self._row, self._col, self._value

    def sum(self, dim: int = 1) -> Tensor:
        """Sums the values along one dimension, giving the weighted degree.

        Args:
            dim (int): 1 to sum along rows, 0 to sum along columns.

        Returns:
            Tensor: The per-node sum.
        """
        length = self._size[0] if dim == 1 else self._size[1]
        index = self._row if dim == 1 else self._col
        out = torch.zeros(length, device=self._value.device, dtype=self._value.dtype)
        return out.scatter_add_(0, index, self._value)

    def set_value(self, value: Tensor) -> "SparseAdjacency":
        """Returns a copy carrying different values for the same structure.

        Args:
            value (Tensor): The new values, in the order returned by `coo`.

        Returns:
            SparseAdjacency: The updated adjacency.
        """
        return SparseAdjacency(self._row, self._col, self._size, value, is_sorted=True)

    def to(self, device: Any) -> "SparseAdjacency":
        """Moves the adjacency to a device.

        Args:
            device (Any): The target device.

        Returns:
            SparseAdjacency: The adjacency on the requested device.
        """
        return SparseAdjacency(
            self._row.to(device),
            self._col.to(device),
            self._size,
            self._value.to(device),
            is_sorted=True,
        )


class AdversarialPerturbation:
    """Adversarial perturbations of some tensors (e.g. embedding tables or item
    features) that increase a loss, every row within an L2 norm of `eps`: in a
    single step by FGSM (`fgsm`, as in X. He et al., SIGIR '18), or in `nb_iter`
    steps by MSAP (`msap`, as in V. W. Anelli et al., FLAIRS '21).

    The loss is given as `loss_fn(deltas, batch)`, the loss of a batch with the
    tensors perturbed by `deltas`, over some batches: the gradient is the sum of
    those of the batches, so a large set of examples (e.g. a whole training set,
    `pairwise_batches`) is attacked a block at a time. The perturbations are
    constants, never part of the graph of the model.

    Args:
        eps (float): The largest L2 norm of every row of a perturbation.
        eps_iter (Optional[float]): The L2 norm of every row of an MSAP step.
            Defaults to None, `2.5 * eps / nb_iter`.
        nb_iter (int): Number of MSAP steps. Defaults to 1.

    Raises:
        ValueError: If `eps` is negative, `eps_iter` is not positive or `nb_iter`
            is lower than 1.
    """

    def __init__(self, eps: float, eps_iter: Optional[float] = None, nb_iter: int = 1):
        if eps < 0:
            raise ValueError(f"eps must not be negative, got {eps}.")
        if nb_iter < 1:
            raise ValueError(f"nb_iter must be at least 1, got {nb_iter}.")
        if eps_iter is not None and eps_iter <= 0:
            raise ValueError(f"eps_iter must be positive, got {eps_iter}.")

        self.eps = eps
        self.nb_iter = nb_iter
        self.eps_iter = 2.5 * eps / nb_iter if eps_iter is None else eps_iter

    def fgsm(
        self,
        tensors: Sequence[Tensor],
        loss_fn: Callable[[List[Tensor], Any], Tensor],
        batches: Sequence[Any]
    ) -> List[Tensor]:
        """The FGSM perturbations: of norm `eps` along the gradient of the loss,
        in every row it depends on (zero in the others).

        Args:
            tensors (Sequence[Tensor]): The tensors to perturb.
            loss_fn (Callable[[List[Tensor], Any], Tensor]): The loss of a batch,
                with the tensors perturbed by the given perturbations.
            batches (Sequence[Any]): The batches the loss is summed over.

        Returns:
            List[Tensor]: The perturbation of each tensor, of its shape.
        """
        grads = self.gradient([torch.zeros_like(t.detach()) for t in tensors], loss_fn, batches)
        return [self.eps * F.normalize(g, dim=-1) for g in grads]

    def msap(
        self,
        tensors: Sequence[Tensor],
        loss_fn: Callable[[List[Tensor], Any], Tensor],
        batches: Sequence[Any]
    ) -> List[Tensor]:
        """The MSAP perturbations: `nb_iter` steps of norm `eps_iter` along the
        gradient of the loss at the current perturbations, every row projected
        back within norm `eps` after each step.

        Args:
            tensors (Sequence[Tensor]): The tensors to perturb.
            loss_fn (Callable[[List[Tensor], Any], Tensor]): The loss of a batch,
                with the tensors perturbed by the given perturbations.
            batches (Sequence[Any]): The batches the loss is summed over, at
                every step.

        Returns:
            List[Tensor]: The perturbation of each tensor, of its shape.
        """
        deltas = [torch.zeros_like(t.detach()) for t in tensors]
        for _ in range(self.nb_iter):
            grads = self.gradient(deltas, loss_fn, batches)
            deltas = [
                self.project(d + self.eps_iter * F.normalize(g, dim=-1))
                for d, g in zip(deltas, grads)
            ]
        return deltas

    def gradient(
        self,
        deltas: Sequence[Tensor],
        loss_fn: Callable[[List[Tensor], Any], Tensor],
        batches: Sequence[Any]
    ) -> List[Tensor]:
        """The gradient of the loss, summed over the batches, with respect to the
        perturbations, at `deltas`. Computed even where gradients are disabled
        (e.g. while evaluating), and only with respect to the perturbations.

        Args:
            deltas (Sequence[Tensor]): The perturbations the gradient is taken at.
            loss_fn (Callable[[List[Tensor], Any], Tensor]): The loss of a batch,
                with the tensors perturbed by the given perturbations.
            batches (Sequence[Any]): The batches the loss is summed over.

        Returns:
            List[Tensor]: The gradient with respect to each perturbation.
        """
        with torch.enable_grad():
            deltas = [d.detach().requires_grad_() for d in deltas]
            grads = [torch.zeros_like(d) for d in deltas]
            for batch in batches:
                batch_grads = torch.autograd.grad(loss_fn(deltas, batch), deltas, allow_unused=True)
                for g, batch_g in zip(grads, batch_grads):
                    if batch_g is not None:
                        g += batch_g
        return grads

    def project(self, delta: Tensor) -> Tensor:
        """Scale every row of `delta` longer than `eps` down to norm `eps`.

        Args:
            delta (Tensor): A perturbation.

        Returns:
            Tensor: The perturbation, every row within norm `eps`.
        """
        norms = delta.norm(dim=-1, keepdim=True)
        return delta * torch.where(norms > self.eps, self.eps / norms, torch.ones_like(norms))

    @staticmethod
    def pairwise_batches(
        train: sp.spmatrix,
        batch_size: int,
        generator: torch.Generator,
        device: Any = "cpu"
    ) -> List[Tuple[Tensor, Tensor, Tensor]]:
        """The BPR triples of a whole training set: every (user, rated item) pair
        with an unrated item drawn uniformly, in batches of `batch_size` triples.
        Users who rated every item have no triple.

        Args:
            train (sp.spmatrix): The (users x items) training interactions.
            batch_size (int): Triples per batch; the last batch may be smaller.
            generator (torch.Generator): The CPU generator of the unrated items.
            device (Any): The device of the triples. Defaults to "cpu".

        Returns:
            List[Tuple[Tensor, Tensor, Tensor]]: The users, rated items and unrated
                items of every batch, int64.
        """
        train = sp.csr_matrix(train)
        num_items = train.shape[1]

        # The rated pairs, as sorted `user * num_items + item` keys
        users, pos = train.nonzero()
        users, pos = users.astype(np.int64), pos.astype(np.int64)
        rated = np.sort(users * num_items + pos)

        def is_rated(u: np.ndarray, i: np.ndarray) -> np.ndarray:
            keys = u * num_items + i
            found = np.minimum(np.searchsorted(rated, keys), len(rated) - 1)
            return rated[found] == keys

        # Users who rated every item have no unrated item to draw
        keep = np.diff(train.indptr)[users] < num_items
        users, pos = users[keep], pos[keep]

        # Draw the unrated items, again where a rated one came out
        neg = torch.randint(num_items, (len(users),), generator=generator).numpy()
        redraw = np.flatnonzero(is_rated(users, neg))
        while redraw.size:
            neg[redraw] = torch.randint(num_items, (redraw.size,), generator=generator).numpy()
            redraw = redraw[is_rated(users[redraw], neg[redraw])]

        triples = [torch.as_tensor(x, dtype=torch.long, device=device) for x in (users, pos, neg)]
        return list(zip(*(t.split(batch_size) for t in triples)))
