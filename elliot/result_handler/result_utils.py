import numpy as np


def _aggregate(fold_results, key, reducer):
    sample = fold_results[0].get(key, {})
    if not sample:
        return {}

    cutoffs = list(sample.keys())
    metrics = list(next(iter(sample.values())).keys())
    agg = {}

    for k in cutoffs:
        agg[k] = {}
        for metric in metrics:
            values = [
                fold[key][k][metric]
                for fold in fold_results if k in fold[key]
            ]
            if not values:
                continue
            agg[k][metric] = float(reducer(values))

    return agg


def _aggregate_variants(fold_results, key, reducer):
    """Aggregate, variant by variant, results of variants (`{label: {k: {metric:
    value}}}`) under `key` over folds."""
    sample = fold_results[0].get(key, {})
    return {
        label: _aggregate([{key: fold[key][label]} for fold in fold_results], key, reducer)
        for label in sample
    }


def aggregate_val_folds_results(fold_results):
    if not fold_results:
        return {}

    first, last = fold_results[0], fold_results[-1]

    result = {
        "val_results": _aggregate(fold_results, "val_results", np.average),
        "name": first["name"],
        "params": first["params"],
        "val_statistical_results": last["val_statistical_results"],
        "time": [r["time"] for r in fold_results]
    }

    if "val_variant_results" in first:
        result["val_variant_results"] = _aggregate_variants(fold_results, "val_variant_results", np.average)

    return result


def attach_test_fold_stats(best_eval, fold_results):
    if len(fold_results) < 2:
        return
    best_eval["test_mean_results"] = _aggregate(fold_results, "test_results", np.mean)
    best_eval["test_std_results"] = _aggregate(fold_results, "test_results", np.std)
