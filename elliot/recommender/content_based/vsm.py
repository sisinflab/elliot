import torch
from sklearn.preprocessing import normalize

from elliot.dataset import Interactions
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
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, *args, **kwargs)

        payload = self._side_info.get(self.loaders[0])["item_features"]
        features = payload.to_sparse()
        features = TermWeighting.from_name(self.weighting).transform(features)

        # Average of the features of the items each user interacted with
        profiles = normalize(self._implicit_train, norm="l1", axis=1) @ features

        # Row `u` holds the similarity of user `u` with every item
        self.similarity_matrix = Similarity(X=profiles, Y=features, similarity=self.similarity)

        self.params_to_save = ['similarity_matrix']

    def initialize(self):
        self.similarity_matrix.build()

    def predict(self, user_indices, item_indices=None, **kwargs):
        predictions = torch.from_numpy(
            self.similarity_matrix.get_rows(user_indices.numpy(), dense=True)
        )

        if item_indices is None:
            return predictions

        predictions = predictions.gather(1, item_indices.clamp(min=0))
        return predictions
