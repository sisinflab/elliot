"""
This is the implementation of the SRecall metric.
It proceeds from a user-wise computation, and average the values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class SRecall(UserMetric):
    r"""
    Subtopic Recall

    This class represents the implementation of the Subtopic Recall (S-Recall) recommendation metric.

    For further details, please refer to the `paper <https://dl.acm.org/doi/abs/10.1145/2795403.2795405>`_

    .. math::
        \mathrm {SRecall}=\frac{\left|\cup_{i=1}^{K} {subtopics}\left(d_{i}\right)\right|}{n_{A}}

    `feature_data` is a tab-separated file listing, on each line, an item and its
    subtopics (integer ids).

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics:
          - metric: SRecall
            feature_data: path/to/features.tsv
    """

    feature_data: str

    def __init__(self, **params):
        super().__init__(**params)
        self._feature_map = SRecall._load_attribute_file(self.feature_data)

    def user_values(self, recommendations, context):
        # The subtopics of the training items, the denominator of every user's value
        _, items = context.train_data.get_users_items()
        total_features = len({topic for item in items for topic in self._feature_map.get(item, [])})
        relevance = context.relevance.binary_relevance
        return {
            user: self._user_srecall(user_recs, context.cutoff, relevance.get_user_rel(user), total_features)
            for user, user_recs in recommendations.items()
            if relevance.get_user_rel(user)
        }

    def _user_srecall(self, user_recs, cutoff, user_relevant_items, total_features):
        subtopics = len({
            topic
            for item, _ in user_recs[:cutoff] if item in user_relevant_items
            for topic in self._feature_map.get(item, [])
        })
        return subtopics / total_features if total_features != 0 else 0

    @staticmethod
    def _load_attribute_file(attribute_file, separator="\t"):
        feature_map = {}
        with open(attribute_file) as file:
            for line in file:
                line = line.split(separator)
                feature_map[int(line[0])] = list({int(i) for i in line[1:]})
        return feature_map
