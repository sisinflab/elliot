import scipy.sparse as sp
from sklearn.preprocessing import normalize

from elliot.dataset.modular_loaders.materialize import embedding_to_sparse
from elliot.recommender.knn.knn import ItemKNN, UserKNN
from elliot.recommender.modules import TermWeighting
from elliot.utils.registry import model_registry


@model_registry.register()
class AttributeItemKNN(ItemKNN):
    loaders = ["ItemAttributes"]

    # Model hyperparameters
    weighting: str = "tfidf"

    def _neighbor_profiles(self) -> sp.spmatrix:
        payload = self._side_info.get(self.loaders[0])["item_features"]
        features = embedding_to_sparse(payload)
        return TermWeighting.from_name(self.weighting).transform(features)


@model_registry.register()
class AttributeUserKNN(UserKNN):
    loaders = ["ItemAttributes"]

    # Model hyperparameters
    weighting: str = "none"

    def _neighbor_profiles(self) -> sp.spmatrix:
        payload = self._side_info.get(self.loaders[0])["item_features"]
        features = embedding_to_sparse(payload)
        features = TermWeighting.from_name(self.weighting).transform(features)

        # Average of the features of the items each user interacted with
        interactions = normalize(self._implicit_train, norm="l1", axis=1)
        return interactions @ features
