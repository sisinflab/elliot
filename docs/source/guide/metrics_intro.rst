Metrics
======================

Elliot provides 36 evaluation metrics, partitioned into seven families: Accuracy, Rating-Error, Coverage, Novelty, Diversity, Bias, and Fairness.
It is worth mentioning that Elliot is the framework that exposes both the largest number of metrics and the only one considering bias and fairness measures.
Moreover, the user can choose any metric to drive the model selection and the tuning.

.. py:module:: elliot.evaluation.metrics

All the metrics derive from one of two superclasses, by what they compute, both from ``BaseMetric``:

.. autosummary::
    base_metric.BaseMetric
    base_metric.UserMetric
    base_metric.SystemMetric
    base_metric.EvalContext

- ``UserMetric``: a value per user (e.g. Precision, nDCG), averaged over the users. Its values per user feed the
  significance tests and, when the eval rows are sessions, are first averaged per real user.
- ``SystemMetric``: a value over every recommendation at once (e.g. ItemCoverage, Gini index), or several
  (``compute`` returning more names, e.g. REO, one value per item group and the overall one).

A metric is built once, with its parameters, and computed at every evaluation on the recommendations of the eval
rows (``{row: [(item, score), ...]}``, best first, public ids) and an ``EvalContext``: the cutoff, the relevance of
the ground truth (binary or graded), the popularity of the items, the training set and its numbers of users and
items. Its class declares how it is used:

- ``higher_is_better`` (default True): model selection and early stopping maximize the metric, or minimize it
  (e.g. RMSE, ARP);
- ``needs_full_recommendations`` (default False): every item is ranked, not only the top-k ones;
- ``uses_cutoff`` (default True): a metric that does not depend on the cutoff is computed once per evaluation.

Adding a metric
---------------

A new metric derives from ``UserMetric`` or ``SystemMetric`` and is registered under its class name; its
parameters are class-level annotated attributes, with their default (none if required), validated when the
metric is built. It must be registered (its module imported) before the evaluator, or the configuration, is built.

.. code:: python

    from elliot.evaluation.metrics import UserMetric, SystemMetric
    from elliot.utils.registry import metric_registry

    @metric_registry.register()
    class HitsAtK(UserMetric):
        weight: float = 1.0

        def user_value(self, user, user_recs, context):
            relevance = context.relevance.binary_relevance
            return self.weight * sum(relevance.get_rel(user, item) for item, _ in user_recs[:context.cutoff])

    @metric_registry.register()
    class ListedItems(SystemMetric):
        higher_is_better = False

        def eval(self, recommendations, context):
            return len({item for recs in recommendations.values() for item, _ in recs[:context.cutoff]})

and is then listed as any other, with its parameters:

.. code:: yaml

    evaluation:
      metrics:
        - nDCG
        - metric: HitsAtK
          weight: 2

A ``UserMetric`` implements ``user_value`` (computed for every user with at least one relevant item), or
``user_values`` to compute them otherwise; it overrides ``aggregate`` when its value is not their mean (e.g. RMSE,
over every rating). A metric keeps no state between evaluations: files it reads (e.g. a clustering) are read once,
in its ``__init__``, after ``super().__init__(**params)``.

* **Accuracy**

.. autosummary::

    accuracy.auc.AUC
    accuracy.gauc.GAUC
    accuracy.lauc.LAUC
    accuracy.dsc.DSC
    accuracy.f1.F1
    accuracy.extended_f1.ExtendedF1
    accuracy.hit_rate.HR
    accuracy.map.MAP
    accuracy.mar.MAR
    accuracy.mrr.MRR
    accuracy.ndcg.nDCG
    accuracy.ndcg_rendle2020.nDCGRendle2020
    accuracy.precision.Precision
    accuracy.recall.Recall

* **Bias**

.. autosummary::

    bias.aclt.ACLT
    bias.aplt.APLT
    bias.arp.ARP
    bias.pop_reo.PopREO
    bias.extended_pop_reo.ExtendedPopREO
    bias.pop_rsp.PopRSP
    bias.extended_pop_rsp.ExtendedPopRSP

* **Coverage**

.. autosummary::

    coverage.item_coverage.ItemCoverage
    coverage.num_retrieved.NumRetrieved
    coverage.user_coverage.UserCoverage
    coverage.user_coverage_at_n.UserCoverageAtN

* **Diversity**

.. autosummary::

    diversity.gini_index.GiniIndex
    diversity.shannon_entropy.ShannonEntropy
    diversity.srecall.SRecall

* **Fairness**

.. autosummary::

    fairness.bias_disparity_bd.BiasDisparityBD
    fairness.bias_disparity_br.BiasDisparityBR
    fairness.bias_disparity_bs.BiasDisparityBS
    fairness.item_mad_ranking.ItemMADranking
    fairness.item_mad_rating.ItemMADrating
    fairness.user_mad_ranking.UserMADranking
    fairness.user_mad_rating.UserMADrating
    fairness.reo.REO
    fairness.rsp.RSP

* **Novelty**

.. autosummary::

    novelty.efd.EFD
    novelty.extended_efd.ExtendedEFD
    novelty.epc.EPC
    novelty.extended_epc.ExtendedEPC

* **Rating**

.. autosummary::

    rating.mae.MAE
    rating.mse.MSE
    rating.rmse.RMSE