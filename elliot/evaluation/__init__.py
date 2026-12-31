"""
Module description:

"""


from typing import Optional, Tuple

from elliot.namespace import OutputConfig, split_metric
from elliot.utils.write import Writer

from . import metrics
from . import relevance
from .evaluator import Evaluator
from .protocol import collect, CollectedRecs, EvalProtocol, prepare_protocols


def default_evaluator(model) -> Evaluator:
    """The evaluator of a model given none: its `meta.validation_metric`, nDCG at 10 if
    it names none."""
    metric, k = split_metric(model.model_config.meta.validation_metric or "nDCG")
    return Evaluator(metrics=[metric], cutoffs=[k or 10])


def score_model(
    model,
    fold,
    evaluator: Evaluator,
    output_config: Optional[OutputConfig] = None,
    label: str = "test",
    it: Optional[int] = None
) -> Tuple[dict, dict]:
    """Score a model and its variants on the eval rows of a fold, writing its
    recommendations to `output_config.recs` if it saves them (`meta.save_recs`): what every
    evaluation of a model does, at every validation epoch as in the final test.

    Args:
        model (AbstractRecommender): The model.
        fold (DataSet): The fold, its protocol attached.
        evaluator (Evaluator): Computes the metrics.
        output_config (OutputConfig, optional): The folders to write to; needed only by a
            model saving its recommendations.
        label (str): "val" or "test". Defaults to "test".
        it (int, optional): The epoch (0-based) of a validation, in the name of the
            recommendations file.

    Returns:
        Tuple[dict, dict]: The results of the model, by cutoff (`Evaluator.score`), and
            those of its variants (`Evaluator.score_variants`).
    """
    meta = model.model_config.meta
    options = {
        "label": label,
        "batch_size": model.model_config.eval_batch_size,
        "session_strategy": meta.session_strategy
    }
    collected, results = evaluator.score(model, fold, **options)
    variant_results = evaluator.score_variants(model, fold, **options)

    if meta.save_recs:
        model.logger.info(f"Writing recommendations at: {output_config.recs}")
        Writer().write_recommendations(
            recommendations=collected.recs,
            save_folder=output_config.recs,
            model_name=model.run_name,
            it=it,
            header=meta.rec_writer.header,
            columns=meta.rec_writer.columns,
            sep=meta.rec_writer.sep,
            ext=meta.rec_writer.ext
        )
    return results, variant_results
