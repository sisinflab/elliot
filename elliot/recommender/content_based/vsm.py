import torch
from sklearn.preprocessing import normalize

from elliot.dataset import Interactions
from elliot.dataset.modular_loaders.materialize import embedding_to_sparse
from elliot.namespace import RecommenderConfig
from elliot.recommender.base_recommender import TraditionalRecommender
from elliot.recommender.modules import Similarity, TermWeighting
from elliot.utils.registry import model_registry


@model_registry.register()
class VSM(TraditionalRecommender):
    loaders = ["ItemAttributes"]

    # Model hyperparameters
    similarity: str = "cosine"
    weighting: str = "tfidf"

    def __init__(
        self,
        params: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(params, seed, interactions, *args, **kwargs)

        payload = self._side_info.get(self.loaders[0])["item_features"]
        features = embedding_to_sparse(payload)
        features = TermWeighting.from_name(self.weighting).transform(features)

        # Average of the features of the items each user interacted with
        profiles = normalize(self._implicit_train, norm="l1", axis=1) @ features

        self._backend = Similarity(X=profiles, Y=features, similarity=self.similarity)

        self.params_to_save = ['similarity_matrix']

    def initialize(self):
        # Row `u` holds the similarity of user `u` with every item. The matrix is
        # mostly dense: without room for it, `predict` computes the rows it needs
        self.similarity_matrix = None
        if self._backend.fits_in_memory():
            self.similarity_matrix = self._backend.compute_similarity()
        else:
            self.logger.info(
                "The similarity matrix does not fit in memory: computing its rows batch by batch",
                extra={"context": {"estimated_gib": round(self._backend.estimate_bytes() / 2 ** 30, 1)}}
            )

    def predict(self, user_indices, item_indices=None, **kwargs):
        users = user_indices.numpy()
        if self.similarity_matrix is None:
            similarities = self._backend.compute_rows(users, dense=True)
        else:
            similarities = self.similarity_matrix[users].toarray()

        predictions = torch.from_numpy(similarities)

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
