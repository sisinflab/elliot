"""
This is the implementation of the GroupAUC metric.
It proceeds from a user-wise computation, and average the AUC values over the users.
"""

from elliot.evaluation.metrics.base_metric import UserMetric
from elliot.utils.registry import metric_registry


@metric_registry.register()
class GAUC(UserMetric):
    r"""
    Group Area Under the Curve

    This class represents the implementation of the GroupAUC recommendation metric.
    Passing 'GAUC' to the metrics list will enable the computation of the metric.

    "Deep Interest Network for Click-Through Rate Prediction" KDD '18 by Zhou, et al.

    For further details, please refer to the `paper <https://www.ijcai.org/Proceedings/2019/0319.pdf>`_

    Note:
        It calculates the AUC score of each user, and finally obtains GAUC by weighting the user AUC.
        It is also not limited to k. Due to our padding for `scores_tensor` in `RankEvaluator` with
        `-np.inf`, the padding value will influence the ranks of origin items. Therefore, we use
        descending sort here and make an identity transformation  to the formula of `AUC`, which is
        shown in `auc_` function. For readability, we didn't do simplification in the code.

    .. math::
        \mathrm {GAUC} = \frac {{{M} \times {(M+N+1)} - \frac{M \times (M+1)}{2}} -
        \sum\limits_{i=1}^M rank_{i}} {{M} \times {N}}

    :math:`M` is the number of positive samples.

    :math:`N` is the number of negative samples.

    :math:`rank_i` is the descending rank of the ith positive sample.

    To compute the metric, add it to the config file adopting the following pattern:

    .. code:: yaml

        metrics: [GAUC]
    """

    needs_full_recommendations = True
    uses_cutoff = False

    def user_value(self, user, user_recs, context):
        relevant = context.relevance.binary_relevance.get_user_rel(user)
        neg_num = context.num_items - len(context.train_data.get_dict()[user]) - len(relevant) + 1
        pos_ranks = [r for r, (item, _) in enumerate(user_recs) if item in relevant]
        return sum((neg_num - r_r + p_r) / neg_num for p_r, r_r in enumerate(pos_ranks)) / len(relevant)
