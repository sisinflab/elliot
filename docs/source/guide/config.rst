Configuration file
======================


Input Data Configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The first key component of the config file is the ``data_config`` section.

.. code:: yaml

    experiment:
      data_config:
        strategy: dataset|fixed|hierarchy
        dataset_path: this/is/the/path.tsv
        root_folder: this/is/the/path
        train_path: this/is/the/path.tsv
        validation_path: this/is/the/path.tsv
        test_path: this/is/the/path.tsv
        side_information:
            - dataloader: ChainedKG|ItemAttributes|VisualAttribute
              map: this/is/the/path.tsv
              features: this/is/the/path.tsv
              properties: this/is/the/path.conf

In this section, we can define which input files and how they should be loaded.

In the following, we will consider as datasets, tab-separated-value files that contain one interaction per row, in the format:

``UserID`` ``ItemID`` ``Rating`` [ ``TimeStamp`` ]

where ``TimeStamp`` is optional.

Strategies
"""""""""""
According to the kind of data we have, we can choose among three different loading strategies: ``dataset``, ``fixed``, ``hierarchy``.

``dataset`` assumes that the input data is NOT previously split in training, validation, and test set.
For this reason, ONLY if we adopt a dataset strategy we can later perform prefiltering and splitting operations.

``dataset`` takes just ONE default parameter: ``dataset_path``, which points to the stored dataset.

.. code:: yaml

    experiment:
      data_config:
        strategy: dataset
        dataset_path: this/is/the/path.tsv

``fixed`` strategy assumes that our data has been previously split into training/validation/test sets or training/test sets.
Since data is supposed as previously split, no further prefiltering and splitting operation is contemplated.

``fixed`` takes two mandatory parameters: ``train_path`` and ``test_path``, and one optional parameter, ``validation_path``.

.. code:: yaml

    experiment:
      data_config:
        strategy: fixed
        train_path: this/is/the/path.tsv
        validation_path: this/is/the/path.tsv
        test_path: this/is/the/path.tsv

The last strategy is ``hierarchy``.
``hierarchy`` is designed to load a dataset that has been previously split and filtered with Elliot.
Here, the data is assumed as split and no further prefiltering and splitting operations are needed.

``hierarchy`` takes one mandatory parameter, ``root_folder``, that points to the folder where we previously stored the split files.

.. code:: yaml

    experiment:
      data_config:
        strategy: hierarchy
        root_folder: this/is/the/path

Data Loaders
"""""""""""""""""
Within the ``data_config`` section, we can also enable data-specific Data Loaders.
Each Data Loader is designed to handle a specific kind of additional data.

It is possible to enable a Data Loader by inserting the field ``dataloader`` and passing the corresponding name.
For instance, the Visual Data Loader lets the user consider precomputed visual feature vectors or (inclusive) images.

To pass the required parameters to the Data Loader, we use a specific subsection, named ``side_information``.
There we can enable the required (by the specific Data Loader) fields and insert the corresponding values.

An example can be:

.. code:: yaml

    experiment:
      data_config:
        strategy: fixed
        dataloader: VisualLoader
        train_path: this/is/the/path.tsv
        test_path: this/is/the/path.tsv
        side_information:
            feature_data: this/is/the/path/to/features.npy

For further details regarding the Data Loaders, please refer to the :ref:`section<Loaders>`.

Data Prefiltering
"""""""""""""""""""""""

Elliot provides several prefiltering strategies.
To enable Prefiltering operations, we can insert the corresponding block into our config file.
Moreover it is possible to specify multiple prefiltering steps by set multiple strategy into prefiltering section:

.. code:: yaml

    experiment:
      prefiltering:
        - strategy: global_threshold|user_average|user_k_core|item_k_core|iterative_k_core|n_rounds_k_core|cold_users
          threshold: 3|average
          core: 5
          rounds: 2
        - strategy: global_threshold|user_average|user_k_core|item_k_core|iterative_k_core|n_rounds_k_core|cold_users
          threshold: 3|average
          core: 5
          rounds: 2

In detail, Elliot provides eight main prefiltering approaches: ``global_threshold``,
``user_average``, ``user_k_core``, ``item_k_core``, ``iterative_k_core``, ``n_rounds_k_core``, ``cold_users``.

``global_threshold`` assumes a single system-wise threshold to filter out irrelevant transactions.
``global_threshold`` takes one mandatory parameter, ``threshold``.
``threshold`` takes, as values, a **float** (ratings >= threshold will be kept), or the string *average*. With average, the system computes the global mean of the rating values and filters out all the ratings below.

.. code:: yaml

    experiment:
      prefiltering:
        strategy: global_threshold
        threshold: 3

.. code:: yaml

    experiment:
      prefiltering:
        strategy: global_threshold
        threshold: average

``user_average`` has no parameters, and the system filters out the ratings below each user rating values mean.

.. code:: yaml

    experiment:
      prefiltering:
        strategy: user_average

``user_k_core`` filters out all the users with a number of transactions lower than the given k core.
It takes a parameter, ``core``, where the user passes an **int** corresponding to the desired value.

.. code:: yaml

    experiment:
      prefiltering:
        strategy: user_k_core
        core: 5

``item_k_core`` filters out all the items with a number of transactions lower than the given k core.
It takes a parameter, ``core``, where the user passes an **int** corresponding to the desired value.

.. code:: yaml

    experiment:
      prefiltering:
        strategy: item_k_core
        core: 5

``iterative_k_core`` runs iteratively user_k_core, and item_k_core until the dataset is no further modified.
It takes a parameter, ``core``, where the user passes an **int** corresponding to the desired value.

.. code:: yaml

    experiment:
      prefiltering:
        strategy: iterative_k_core
        core: 5

``n_rounds_k_core`` runs iteratively user_k_core, and item_k_core for a specified number of rounds.
It takes the first parameter, ``core``, where the user passes an **int** corresponding to the desired value.
It takes the second parameter, ``rounds``, where the user passes an **int** corresponding to the desired value.

.. code:: yaml

    experiment:
      prefiltering:
        strategy: n_rounds_k_core
        core: 5
        rounds: 2

``cold_users`` filters out all the users with a number of interactions higher than a given threshold.
It takes a parameter, ``threshold``, where the user passes an **int** corresponding to the desired value.

.. code:: yaml

    experiment:
      prefiltering:
        strategy: cold_users
        threshold: 3

Data Splitting
""""""""""""""""""
Elliot provides several splitting strategies.
To enable the splitting operations, we can insert the corresponding section:

.. code:: yaml

    experiment:
      splitting:
        save_on_disk: True
        save_folder: this/is/the/path/
        test_splitting:
            strategy: fixed_timestamp|temporal_hold_out|random_subsampling|random_cross_validation
            timestamp: best|1609786061
            test_ratio: 0.2
            leave_n_out: 1
            folds: 5
        validation_splitting:
            strategy: fixed_timestamp|temporal_hold_out|random_subsampling|random_cross_validation
            timestamp: best|1609786061
            test_ratio: 0.2
            leave_n_out: 1
            folds: 5

Before deepening the splitting configurations, we can configure Elliot to save on disk the split files, once the splitting operation is completed.

To this extent, we can insert two fields into the section: ``save_on_disk``, and ``save_folder``.

``save_on_disk`` enables the writing process, and ``save_folder`` specifies the system location where to save the split files:

.. code:: yaml

    experiment:
      splitting:
        save_on_disk: True
        save_folder: this/is/the/path/

Now, we can insert one (or two) specific subsections to detail the train/test, and the train/validation splitting via the corresponding fields:
``test_splitting``, and ``validation_splitting``.
``test_splitting`` is clearly mandatory, while ``validation_splitting`` is optional.
Since the two subsections follow the same guidelines, here we detail ``test_splitting`` without loss of generality.

Elliot enables four splitting families: ``fixed_timestamp``, ``temporal_hold_out``, ``random_subsampling``, ``random_cross_validation``.

``fixed_timestamp`` assumes that there will be a specific timestamp to split prior interactions (train) and future interactions.
It takes the parameter ``timestamp``, that can assume one of two possible kind of values: a **long** corresponding to a specific timestamp, or the string *best* computed following `Anelli et al. <https://doi.org/10.1007/978-3-030-15712-8_63>`_

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: fixed_timestamp
            timestamp: 1609786061

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: fixed_timestamp
            timestamp: best

``temporal_hold_out`` relies on a temporal split of user transactions. The split can be realized following two different approaches: a *ratio-based* and a *leave-n-out-based* approach.
If we enable the ``test_ratio`` field with a **float** value, Elliot splits data retaining the last (100 * ``test_ratio``) % of the user transactions for the test set.
If we enable the ``leave_n_out`` field with an **int** value, Elliot retains the last ``leave_n_out`` transactions for the test set.

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: temporal_hold_out
            test_ratio: 0.2

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: temporal_hold_out
            leave_n_out: 1

``random_subsampling`` generalizes random hold-out strategy.
It takes a ``test_ratio`` parameter with a **float** value to define the train/test ratio for user-based hold-out splitting.
Alternatively, it can take ``leave_n_out`` with an **int** value to define the number of transaction retained for the test set.
Moreover, the splitting operation can be repeated enabling the ``folds`` field and passing an **int**.
In that case, the overall splitting strategy corresponds to a user-based random subsampling strategy.

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: random_subsampling
            test_ratio: 0.2

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: random_subsampling
            test_ratio: 0.2
            folds: 5

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: random_subsampling
            leave_n_out: 1
            folds: 5

``random_cross_validation`` adopts a k-folds cross-validation splitting strategy.
It takes the parameter ``folds`` with an **int** value, that defines the overall number of folds to consider.

.. code:: yaml

    experiment:
      splitting:
        test_splitting:
            strategy: random_cross_validation
            folds: 5

Evaluation Target and Negative Sampling
""""""""""""""""""""""""""""""""""""""""
The ``evaluation.protocol`` block defines the evaluation protocol: ``target`` decides what each evaluation row predicts
(a single value for the whole experiment), ``negative_sampling`` decides which candidates each row is ranked against
(the whole catalog, if absent). Negative items can be read from files or sampled at random for each user.
``mask_seen`` excludes already-seen items from full-ranking recommendations, and ``user_filter`` restricts the
evaluation to the users listed in a file (one id per line, in the ``public`` or ``private`` id space).

.. code:: yaml

    experiment:
      evaluation:
        protocol:
          target: all|first|last|random|successive
          mask_seen: True
          negative_sampling:
            strategy: fixed|random
            read_folder: path/to/folder
            num_negatives: 99
          user_filter:
            path: path/to/users.tsv
            id_space: public|private

For further details regarding the available targets, the file format and other features, please refer to the :ref:`section<Evaluation Protocol>`.

Dataset Name Configuration
""""""""""""""""""""""""""""
Elliot needs a MANDATORY field, ``dataset``, that identifies the name of the dataset used for the experiment. This information is used in the majority of the experimental steps, to identify the experiment and save the files correctly:

.. code:: yaml

    experiment:
      dataset: dataset_name

Output Configuration
"""""""""""""""""""""""
Elliot lets the user specify, in the ``output`` section, where to store the output files: the recommendation lists, the model weights and the evaluation results:

.. code:: yaml

    experiment:
      output:
        recs: this/is/the/path/
        weights: this/is/the/path/
        performance: this/is/the/path/

``recs`` lets the user define the path to the folder to store the recommendation lists.

``weights`` lets the user define the path to the folder to store the model weights.

``performance`` lets the user define the path to the folder to store the evaluation results.

Relative paths start from the folder of the config file, and ``{0}`` is replaced with the dataset name.
If not provided, Elliot creates a *results* folder in the parent folder of the config file location.

Inside it, Elliot creates an experiment-specific folder with the name of the *dataset*, and there it creates the *recs/*, *weights/*, and *performance/* folders, respectively.

Moreover, Elliot creates a *log/* folder in the parent folder of the config file location.


Evaluation Configuration
"""""""""""""""""""""""""""""

Elliot provides several facilities to evaluate recommendation systems.
The majority of the evaluation techniques require the computation of user-specific recommendation lists (some techniques use recommendation systems to perform knowledge completion or other tasks).

To specify the evaluation configuration, we can insert a specific section:

.. code:: yaml

    experiment:
      evaluation:
        cutoffs: [10, 5]
        top_k: 50
        relevance_threshold: 1
        paired_ttest: True
        wilcoxon_test: True
        metrics:
        - nDCG
        - Precision
        - Recall
        - metric: DSC
          beta: 2
        - metric: SRecall
          feature_data: this/is/the/path.tsv

In that section, we can detail the main characteristics of our experimental benchmark.

In particular, we can provide Elliot with the information regarding the metrics we want to compute.
The ``metrics`` field lists the metrics to compute. A metric without parameters is given by its name
(in any case: ``ndcg`` is ``nDCG``); a metric that takes parameters, some of which may be files, by its name
(``metric``) followed by its parameters, as in DSC and SRecall above:

.. code:: yaml

    experiment:
      evaluation:
        cutoffs: [10, 5]
        metrics: [nDCG, Precision, Recall]
        relevance_threshold: 1

The parameters of every metric are validated when the configuration is loaded: an unknown metric, an unknown
parameter, a missing one or a value of the wrong type is an error. Without ``metrics``, Elliot computes nDCG.
The fields ``simple_metrics`` and ``complex_metrics`` of previous versions are refused: they are both ``metrics`` now.


The majority of the evaluation metrics relies on the notions of *cut-off* and *relevance threshold*.

The cut-off is the maximum length of the recommendation list we want to consider when computing the metric.
To pass cut-off values, we can enable the ``cutoffs`` field and pass a single value or a **list of values**. Elliot will compute the evaluation results for each considered cut-off.
If cutoffs field is not provided, Elliot evaluates at 10 (or at ``top_k``, if given).

``top_k`` is the length of the recommendation lists collected for every user, and written with ``save_recs``:
by default, the largest cut-off. A longer list (e.g. ``top_k: 50`` with ``cutoffs: [10, 5]``) only serves to write
longer recommendation lists; ``top_k`` cannot be shorter than the largest cut-off.

The relevance threshold is the minimum value of the rating to consider a test transaction relevant for the evaluation process.
We can pass the relevance threshold value to the corresponding ``relevance_threshold`` field.
If not given, relevance_threshold is set to **0**.

For further details about the available metrics, please see the corresponding :ref:`section<Metrics>`.

Finally, Elliot enables the computation of paired statistical hypothesis tests, namely, *Wilcoxon*, and *Student's paired t-tests*.

To enable them, we can insert the corresponding boolean fields into the evaluation section:

.. code:: yaml

    experiment:
      evaluation:
        paired_ttest: True
        wilcoxon_test: True

All the evaluation results are available in the *performance* folder at the end of the experiment.

Print evaluation results as triples
"""""""""""""""""""""""""""""""""""""""
It is common in the Recommender Systems community to generate the evaluation tables with the format: [method,metric,value].

This choice easily lets use custom pivot tables on the data, and thus enabling several complex analysis.
To obtain additional evaluation summaries in this format, insert the following field:

.. code:: yaml

    experiment:
      print_results_as_triplets: True

Save performance outputs
"""""""""""""""""""""""""""""""""""""""""
By default, Elliot saves performance tables at the end of the experiment. You can control which artifacts are
written via the optional ``results`` block:

.. code:: yaml

    experiment:
      results:
        save_performance: True         # main test results tables
        save_performance_triplets: False
        save_fold_stats: True          # mean/std across folds (if >1 fold)
        save_fold_stats_triplets: False
        save_times: True               # training time table
        save_best_models: True         # JSON with best params
        save_trials: True              # hyperopt trials for each model
        trials_formats: ["json", "tsv"]
        save_statistical: False        # requires paired_ttest/wilcoxon_test in evaluation

Test the config file
""""""""""""""""""""""""""""
Since an experiment may take a long time, a possible error in the configuration file in the last model configuration can lead to a severe waste of time.
To avoid common mistakes in config file creation, Elliot provides a specific field that tests our configuration file before the actual run of the experiment.
The feature can be activated as follows:

.. code:: yaml

    experiment:
      config_test: True

**NOTE: The configuration test uses small data mock-ups. Consequently, some model parameter values (e.g. a high value of the neighborhood for Item-kNN) do no fit.
In such cases, uses compatible values for testing, then remove** ``config_test`` **field and run the full experiment.**

GPU Acceleration
"""""""""""""""""
The ``device`` field selects where the models run:

.. code:: yaml

    experiment:
      device: auto   # auto | cpu | cuda | cuda:1 | mps

``auto`` prefers CUDA when available, then Apple ``mps`` on new Mac machines, otherwise CPU.
``cuda:1`` runs the whole experiment on the second GPU, the only one Elliot lets CUDA see
(``CUDA_VISIBLE_DEVICES=1``): useful on machines whose GPUs are shared.
Without ``device``, the ``ELLIOT_DEVICE`` environment variable is used, if set.
If you run on Apple Silicon and hit unsupported operations, consider setting
``PYTORCH_ENABLE_MPS_FALLBACK=1`` to enable CPU fallback.

Verbosity
"""""""""
The ``verbose`` field (default ``True``) decides what the terminal shows of the experiment:

.. code:: yaml

    experiment:
      verbose: False

With ``True`` the informative messages and the progress bars (data, negative sampling,
training epochs, similarities, evaluation); with ``False`` only warnings and errors.
The log file in ``log/`` keeps every message either way. Used as a library, the same
switch is ``logging.init(verbose=False)`` (``from elliot.utils import logging``), or
``logging.set_verbose`` at any time.

Logging
"""""""
The ``logging`` section sets the levels, the format and the rotation of the terminal and
of the log file (all optional, defaults shown):

.. code:: yaml

    experiment:
      logging:
        console_level: INFO     # DEBUG | INFO | WARNING | ERROR | CRITICAL
        file_level: DEBUG
        max_bytes: 5000000      # size of a log file before it is rotated
        backup_count: 5         # rotated log files kept
        json_file_logs: True    # a JSON object per line in the log file
        include_location: True  # file and line of every message
        color_console: True
        app_name: elliot        # in the messages and in the name of the log file

Like any field, it can be overridden from the command line, e.g.
``experiment.logging.console_level=DEBUG``. Used as a library, the section is the first
argument of ``logging.init``, as a dict or a ``LoggingConfig``:
``logging.init({"console_level": "DEBUG"}, verbose=True)``.

Recommendation Model Configuration
"""""""""""""""""""""""""""""""""""""""""
To include the recommendation models, Elliot provides a straightforward syntax.

First, we can create a new section in the experiment, named ``models``:


.. code:: yaml

    experiment:
      models:

Then, we can insert a **list** of recommendation models in which each model respects the following syntax:


.. code:: yaml

    experiment:
      models:
        model_0:
          meta:
            meta_parameter_0: something
          model_parameter_0: something
          model_parameter_1: something
          model_parameter_2: something
        model_1:
          meta:
            meta_parameter_0: something
          model_parameter_0: something
          model_parameter_1: something
          model_parameter_2: something

meta is a mandatory field that lets the user define some parameters that all recommendation models share, but they can decline differently.

The decision to save model weights and recommendations, the choice of the validation metric and cut-off, the chosen hyperparameter tuning strategy, and the frequency of the evaluation during the training belong to this category.

In detail, use:

``save_recs`` **boolean** field to enable recommendation lists storage

``save_weights`` **boolean** field to enable model weights storage

``validation_metric`` **mixed** field (**string** @ **int**) to define the metric (one of ``evaluation.metrics``, by its name) and the cut-off used for the model selection, maximized or minimized as the metric declares (e.g. RMSE is minimized). If not provided it takes the first metric, and the first cut-off.

``validation_rate`` **int** field: where applicable, define the iteration interval for the validation and test evaluation

``hyper_opt_alg`` **string** field: it defines the hyperparameter tuning strategy (e.g., ``grid``, ``tpe``, ``rand``)

``hyper_max_evals`` **int** field: defines the number of samples to consider for hyperparameter evaluation. It is required
when using Hyperopt distributions; for ``grid`` it can be omitted (full grid) or set to at least the grid size.

To fully understand how to conduct hyperparameter optimization in Elliot, please refer to the corresponding :ref:`section<Hyperparameter Optimization>`.

Finally, *model_parameter_0*, *model_parameter_1*, and *model_parameter_2* represents the model-specific parameters.

For further details on model-specific parameters see the corresponding :ref:`section<Recommendation Models>`.

Example:

.. code:: yaml

    experiment:
      models:
        KaHFMEmbeddings:
          meta:
            hyper_max_evals: 20
            hyper_opt_alg: tpe
            validation_rate: 1
            save_weights: True
            save_recs: True
            validation_metric: nDCG@10
          epochs: 100
          batch_size: -1
          lr: 0.0001
          l_w: 0.005
          l_b: 0
