Evaluation of recommendation files
==================================

Sometimes the recommendations to evaluate were already computed: by a model of an
earlier experiment (written with ``meta.save_recs``), by another framework, or by an
external baseline. Elliot evaluates them in the running experiment, on the same test
fold, with the same protocol and metrics as the models, and reports them beside the
models, under ``external_recs``:

.. code:: yaml

    experiment:
      ...
      evaluation:
        metrics: [nDCG, HR]
      external_recs:
        - path: ../results/{0}/recs/my_model.tsv   # a single file
          name: MyModel                              # defaults to the file name
        - folder: ../baselines/{0}                   # every file of a folder
          id_space: private
          reader:
            sep: ","
            header: true
            ext: [".csv"]
      models:
        ItemKNN:
          ...

Recommendations are not models: nothing is trained or validated, and they take no
part in any hyperparameter search. Their results (no loss) join those of the models in
the performance files and in the WandB summary.

Entries
-------

Every entry of ``external_recs`` takes:

- ``path``: a file of recommendations, or ``folder``: a folder whose files are evaluated
  each on its own (exactly one of them).
- ``name``: the name of the recommendations of ``path`` (by default its file name,
  without extension). The files of a folder are named after their files. A name
  already taken by a model of the experiment (e.g. the recommendations it has just
  written) is reported as ``<name>-external``.
- ``id_space``: ``public`` (default), the dataset's user and item ids, or ``private``,
  Elliot's indices of the training users and items.
- ``reader``: how to read the files, as the reader of the dataset: ``sep`` (default a
  tab), ``header`` (default ``false``), ``columns`` (``user_id_col``, ``item_id_col``
  and ``rating_col``, the score), and, for a folder, ``ext`` and ``patterns``.

A file has a row per recommended (user, item, score). Without a score column, the
order of the file ranks the items of each user. Rows whose user or item is not in the
training set, or whose score is invalid, are dropped with a warning; a user-item pair
listed more than once keeps its best score.

How they are evaluated
----------------------

The recommendations are scored exactly as a model's are, on the eval rows of the test
fold: with ``mask_seen`` the items seen in training are never ranked, with
``negative_sampling`` only the sampled candidates are ranked, and the items a user was
not recommended are never ranked (a list shorter than the cutoff stays shorter).

External recommendations were computed on a single split, so they need a single test
fold: with several (e.g. cross-validation) the experiment stops before training.

Recommendations written by Elliot
---------------------------------

The recommendations Elliot writes with ``meta.save_recs`` have a header row of column
indices by default: read them with ``reader: {header: true, columns: {user_id_col: "0",
item_id_col: "1", rating_col: "2"}}``, or write them without it
(``meta.rec_writer: {header: false}``) and read them with the default reader.

From Python
-----------

The same evaluation is available on a fold built by hand (see :doc:`library`):

.. code:: python

    from elliot.evaluation import Evaluator
    from elliot.recommender.external import RecommendationFile

    recs = RecommendationFile("my_model.tsv", dataset, name="MyModel")
    _, results = Evaluator(metrics=["nDCG"], cutoffs=[10]).score(recs, dataset)

    # Or every file of an ``external_recs`` entry
    for recs in RecommendationFile.from_config({"folder": "../baselines"}, dataset):
        _, results = Evaluator(metrics=["nDCG"], cutoffs=[10]).score(recs, dataset)
