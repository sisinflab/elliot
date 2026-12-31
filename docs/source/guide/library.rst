Elliot as a library
===================

``run_experiment`` runs a whole experiment from a configuration file. Its components
can also be composed by hand, in Python, without a configuration: each takes its own
arguments (or the section of the configuration it reads, as an object or as a dict),
never the whole experiment configuration. The pipeline below is the one
``run_experiment`` runs, step by step.

.. code:: python

    from elliot.dataset import DataSetLoader, Splitter
    from elliot.evaluation import Evaluator, EvalProtocol
    from elliot.hyperoptimization import evaluate, train
    from elliot.recommender import BPRMF
    from elliot.utils import logging

    # Logging to the terminal and to log/ (run_experiment initializes it itself);
    # verbose=False shows only warnings and errors in the terminal, without progress bars
    logging.init(verbose=True)

    # Data: read (userId, itemId, rating, timestamp) and pre-filtered
    loader = DataSetLoader(
        {"strategy": "dataset", "dataset_path": "dataset.tsv", "reader": {"header": True}},
        prefiltering_config=[{"strategy": "user_k_core", "core": 5}]
    )

    # Split into folds, then wrapped into a DataSet per fold
    splitter = Splitter(loader.dataframe, {"test_splitting": {"strategy": "temporal_holdout", "test_ratio": 0.2}},
                        seed=42, has_real_timestamps=loader.has_real_timestamps)
    val_data, main_data = loader.build(splitter.process_splitting())
    dataset = main_data[0]

    # Evaluation protocol of the fold: which rows are evaluated, with which candidates
    # (optional: by default full ranking, items already seen excluded)
    dataset.protocol = EvalProtocol(dataset, protocol_config={"negative_sampling": None, "mask_seen": True})

    # Training: hyperparameters as a dict, validated as in a configuration file; the
    # model is validated on the fold with the evaluator's first metric
    evaluator = Evaluator(metrics=["nDCG", "HR"], cutoffs=[10, 20])
    outcome = train(BPRMF, {"factors": 64, "lr": 0.001, "epochs": 20}, dataset, evaluator, seed=42)

    # Test: the metrics of the trained model on the fold
    report = evaluate(outcome.model, dataset, evaluator)
    print(report["test_results"][10])

The components and what they take:

- ``DataSetLoader(data_config, prefiltering_config)`` reads the tabular files of
  ``data_config`` (any loading strategy: ``dataset``, ``fixed``, ``hierarchy``) and
  pre-filters a single dataset (``loader.dataframe``); ``DataSetLoader.from_config(config)``
  reads both from an experiment configuration. ``loader.build(splits)`` wraps the splits
  into a ``DataSet`` per fold; data read already split (``fixed``, ``hierarchy``) need
  none (``loader.build()``).
- ``Splitter(data, splitting_config, seed, has_real_timestamps)`` splits a single dataset
  (``process_splitting()``): the same data can be split again, with other strategies or
  seeds, without reading it again. Models declaring side information (``loaders``) are announced with
  ``loader.expect_models(names)``, so that it is released after the last of them.
- ``EvalProtocol(dataset, protocol_config, seed)`` builds the eval rows of a fold (``target``,
  ``negative_sampling``, ``mask_seen``, ``user_filter``), attached as
  ``dataset.protocol``; ``train`` and ``tune`` attach ``EvalProtocol(fold)`` to the
  folds without one.
- ``Evaluator(evaluation_config)``, or ``Evaluator(metrics=..., cutoffs=...)`` and any
  other field of ``evaluation`` as keywords, evaluates on a fold. Its metrics are names, or
  dicts with the name and the parameters of a metric (``{"metric": "DSC", "beta": 2}``),
  built once (see :doc:`metrics_intro` to add one):
  ``evaluator.score(model, dataset)`` collects the recommendations of the model on the
  eval rows of the fold and returns them with their metrics, by cutoff.
- ``train(model_class, model_config, fold, evaluator, seed, output_config, validate)``
  (``elliot.hyperoptimization``) builds a model on the training data of the fold, with
  its hyperparameters as a dict (or as its configuration class,
  ``recommender_config_class(BPRMF)``) with fixed values, and trains it with the
  procedure of its type, validating it on the fold. It returns an outcome whose
  ``model`` is the trained model. ``output_config`` (``OutputConfig(recs, weights,
  performance)``, or a dict of its folders) is needed only to write recommendations or
  weights (``meta.save_recs``, ``meta.save_weights``, ``meta.save_pretrained``).
- ``tune(model_class, search_space, val_folds, test_fold, evaluator, seed, output_config)``
  searches the hyperparameters: ``search_space`` is written as in a configuration file
  (lists of choices, hyperopt distributions, ``meta.hyper_opt_alg``,
  ``meta.hyper_max_evals``). Every configuration is trained and validated on the
  validation folds, the best one trained on the whole training set of the test fold
  (without a test fold, the model of the best trial is kept). The outcome carries the
  best model (``model``), its hyperparameters (``best_params``) and the trials:

  .. code:: python

      val_data, main_data = loader.build(splitter.process_splitting())  # with validation_splitting
      outcome = tune(BPRMF, {"factors": [32, 64], "lr": ["loguniform", -10, -2],
                             "meta": {"hyper_opt_alg": "tpe", "hyper_max_evals": 10}},
                     val_data[0], main_data[0], evaluator)
      report = evaluate(outcome.model, main_data[0], evaluator)
- ``evaluate(model, fold, evaluator, output_config)`` tests a model on a fold: it returns the
  report of the test (the model's ``name`` and ``params``, ``test_results`` by cutoff
  and, for a model with variants, ``test_variant_results``) and writes its
  recommendations if it saves them (``meta.save_recs``, with ``output_config``).
  ``evaluator.score(model, fold)`` gives the recommendations themselves, with their
  metrics.
- ``ResultHandler(output_config, evaluator, results_config)`` (``elliot.result_handler``) collects the
  results of the models and writes them to the folder ``performance`` of ``output_config``: test results by
  cutoff, times, best configurations, trials and, if the evaluator computes them,
  significance tests. ``results_config`` (``ResultsConfig``, or a dict of its fields, the
  ``results`` section of a configuration) says what to write.
  ``add_outcome(name, outcome, report)`` adds a model from the outcome of ``train`` or
  ``tune`` and the report of its test, ``save_outputs()`` writes everything:

  .. code:: python

      result_handler = ResultHandler({"performance": "results/performance"}, evaluator)
      report = evaluate(outcome.model, test_fold, evaluator)
      result_handler.add_outcome("BPRMF", outcome, report)
      result_handler.save_outputs()
- Recommendations computed elsewhere are scored as a model through a
  ``RecommendationFile`` (``elliot.recommender.external``, see :doc:`external_recs`).

The loops over models and folds and the WandB logging are the orchestration of
``run_experiment`` (``elliot.hyperoptimization.run_fold``, which translates the
configuration of a model into the arguments of ``tune``, then ``evaluate``), which reads the experiment
configuration and shares a single ``Evaluator`` and ``ResultHandler`` among every model.
