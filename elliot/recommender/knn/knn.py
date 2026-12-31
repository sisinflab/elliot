from abc import abstractmethod
import scipy.sparse as sp
import torch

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
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        self._URM = self._implicit_train if self.implicit else self._train

        self.similarity_matrix = Similarity(
            X=self._neighbor_profiles(),
            similarity=self.similarity,
            num_neighbors=self.neighborhood,
            asymmetric_alpha=self.asymmetric_alpha,
            alpha=self.alpha,
            beta=self.beta,
            l1_normalize=self.normalize_similarity,
            transpose=self.transpose_similarity
        )

        self.params_to_save = ['similarity_matrix']

    @abstractmethod
    def _neighbor_profiles(self) -> sp.spmatrix:
        """The profiles the neighbors are computed from, one per row."""
        raise NotImplementedError()

    def initialize(self):
        self.similarity_matrix.build()


@model_registry.register()
class ItemKNN(KNN):
    transpose_similarity = True

    def _neighbor_profiles(self) -> sp.spmatrix:
        return self._URM.T

    def predict(self, user_indices, item_indices=None, **kwargs):
        similarities = self.similarity_matrix.matrix
        predictions = torch.from_numpy(Similarity.sparse_dot(self._URM[user_indices.numpy()], similarities))

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions


@model_registry.register()
class UserKNN(KNN):
    transpose_similarity = False

    def _neighbor_profiles(self) -> sp.spmatrix:
        return self._URM

    def predict(self, user_indices, item_indices=None, **kwargs):
        similarities = self.similarity_matrix.get_rows(user_indices.numpy())
        predictions = torch.from_numpy(Similarity.sparse_dot(similarities, self._URM))

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
