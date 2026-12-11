from abc import abstractmethod
from typing import Optional
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.preprocessing import normalize

from elliot.dataset import Interactions
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TraditionalRecommender
from elliot.recommender.modules import Similarity
from elliot.utils.registry import model_registry


class KNN(TraditionalRecommender):
    # Model hyperparameters
    neighborhood: int = 40
    similarity: str = "cosine"
    implicit: bool = False
    asymmetric_alpha: float = 0.5
    alpha: float = 1.0
    beta: float = 1.0
    normalize_similarity: bool = False

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(params, seed, interactions, *args, **kwargs)

        self._URM = self._implicit_train if self.implicit else self._train

        self._backend = Similarity(
            X=self._neighbor_profiles(),
            similarity=self.similarity,
            num_neighbors=self.neighborhood,
            asymmetric_alpha=self.asymmetric_alpha,
            alpha=self.alpha,
            beta=self.beta
        )

        self.params_to_save = ['similarity_matrix']

    @abstractmethod
    def _neighbor_profiles(self) -> sp.spmatrix:
        """The profiles the neighbors are computed from, one per row."""
        raise NotImplementedError()

    def initialize(self):
        # Without room for the whole matrix, `predict` computes the rows it needs
        self.similarity_matrix = None
        if self._backend.fits_in_memory():
            self.similarity_matrix = self._compute_similarity()
        else:
            self.logger.info(
                "The similarity matrix does not fit in memory: computing its rows batch by batch",
                extra={"context": {"estimated_gib": round(self._backend.estimate_bytes() / 2 ** 30, 1)}}
            )

    def _compute_similarity(self, rows: Optional[np.ndarray] = None) -> sp.csr_matrix:
        """The rows `rows` of the similarity matrix, all of them by default."""
        if rows is None:
            w_mat = self._backend.compute_similarity()
        else:
            w_mat = self._backend.compute_rows(rows)

        if self.normalize_similarity:
            w_mat = normalize(w_mat, norm="l1", axis=1)
        return w_mat


@model_registry.register()
class ItemKNN(KNN):
    def _neighbor_profiles(self) -> sp.spmatrix:
        return self._URM.T

    def initialize(self):
        # Every prediction reads the whole matrix, which is always computed.
        # Column `i` holds the neighbors of item `i`
        self.similarity_matrix = self._compute_similarity().T.tocsr()

    def predict(self, user_indices, item_indices=None, **kwargs):
        predictions = torch.from_numpy(Similarity.sparse_dot(self._URM[user_indices.numpy()], self.similarity_matrix))

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions


@model_registry.register()
class UserKNN(KNN):
    def _neighbor_profiles(self) -> sp.spmatrix:
        return self._URM

    def predict(self, user_indices, item_indices=None, **kwargs):
        users = user_indices.numpy()
        if self.similarity_matrix is None:
            similarities = self._compute_similarity(users)
        else:
            similarities = self.similarity_matrix[users]

        predictions = torch.from_numpy(Similarity.sparse_dot(similarities, self._URM))

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
