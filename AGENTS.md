# Elliot – Agent Guide

Elliot is a **configuration-driven recommender-systems evaluation framework**. A single YAML file drives the entire pipeline: data loading → splitting → hyperparameter search → training → evaluation → results.

## Running Experiments

```bash
# CLI (config name without .yaml extension):
python start_experiments.py --config test_config

# Python API:
from elliot.run import run_experiment
run_experiment("config_files/test_config.yaml")
```

## Pipeline Architecture

```
YAML config
  └─► build_namespace()          # elliot/namespace/ – YAML → Pydantic v2 models
        └─► DataSetLoader.build()    # elliot/dataset/ – load, prefilter, split
              └─► for each model, for each test fold (with its validation folds):
                    run_fold()   # elliot/hyperoptimization/runner.py – proxy | run_hyperopt() | run_single()
                      └─► ModelCoordinator → Trainer → model.train_step()
                    run_evaluation()   # test, Evaluator.eval() in elliot/evaluation/
              └─► ResultHandler.add_model()   # elliot/result_handler/ – best test fold
  └─► ResultHandler.save_outputs()   # write reports
```

Key entry point: `elliot/run.py::run_experiment()`, the pipeline itself: it holds only the steps above and the loops over models and test folds (with the callbacks between them), within `wandb_logger.tracking()`; every step lives in its own package (devices: `configure_device` in `elliot/utils/device.py`; side information released after each model by `DataSetLoader.release_side_information`).

## Config File Essentials

`version` (default: the running one) must be the running version of Elliot, `__version__` in `elliot/__init__.py`: `ExperimentConfig` refuses any other. Configurations are validated when loaded (`build_namespace`); there is no dry run (`config_test` was removed and is refused).

Hyperparameter search spaces are expressed inline per-model:
```yaml
models:
  BPRMF:
    meta:
      hyper_opt_alg: tpe        # tpe | grid | rand | anneal | atpe | mix
      hyper_max_evals: 20
      validation_metric: nDCG@10
    factors: [8, 16, 32]            # list = discrete choices (grid or TPE)
    lr: [loguniform, -10, -2]   # hyperopt distribution
    l_u: [quniform, 0, 0.01, 0.001]
```

Reference configs: `config_files/test_config.yaml` (minimal), `config_files/advanced_configuration.yaml` (cross-val, complex metrics, WandB).

## Adding a New Recommender Model

1. **Create the model class** under `elliot/recommender/<category>/my_model.py`.
   - Inherit from one of the superclasses in `elliot/recommender/base_recommender.py`, chosen by the input data, after the mixins the model needs (see below):
     - `NumpyRecommender`: numpy models updating themselves at every batch (`ModelType.ITERATIVE`, e.g. iALS, WRMF), their state in `params_to_save`.
     - `TraditionalRecommender`: numpy/scipy models without gradient training, built once by `initialize()` (KNN, MostPop, SlopeOne). A model never handles memory itself: it may estimate what `initialize()` needs (`estimate_bytes()`, None by default), which `TraditionalTrainer` checks against the memory budget before building; matrices that may not fit whole (e.g. a `Similarity`) are `LazyRows` (see Device / GPU Selection).
     - `TorchRecommender`: torch models on interactions, of type `ModelType.GRADIENT` unless a procedure mixin sets another (see below and Trainer Pattern). A model that sets `manual_optimization = True` optimizes itself in `train_step`; one that sets `self.scheduler` has it stepped after every epoch. Its helpers are `_dense_rows`, which gives dense user rows, `_padded_rows`, which left-aligns and pads the non-zero entries of each row of a sparse matrix, `_cached`, which caches results in eval mode and is cleared by `train()`, and `_per_epoch`, which computes a value once per training epoch (e.g. a graph resampled at every epoch; the trainer calls `train()` at the start of every epoch, which clears it).
     - `ContextRecommender`: feature-based models (FM family) over user/item fields from the `loaders`; it provides `feature_embeddings`, `field_embeddings` and `linear_term`.
     - `SequentialRecommender`: session models.
   - Mixins (same module, plain `ABC`s) add to the superclass what is independent of it, and must be listed before it (otherwise its `type` and `__init__` win), e.g. `class KGIN(KnowledgeAwareMixin, GraphMixin, TorchRecommender)`. A mixin may declare hyperparameters (inherited as the superclass's: `AbstractRecommender.__init_subclass__` collects the annotations of every base but torch's modules) and abstract methods the model must implement.
     - Training procedure (torch only), setting the model's `type`, so a model never sets it itself: `PretrainMixin` (`ModelType.PRETRAIN`: `pretrain_step`, `pretrain_epochs`) and `GANMixin` (`ModelType.GAN`: `discriminator_step`, `generator_step`, their pretraining steps defaulting to them, `d_steps`, `g_steps`, `d_pretrain_epochs`, `g_pretrain_epochs`; no `manual_optimization`, refused at class definition). `AbstractRecommender.__init_subclass__` refuses a model listing more than one of them.
     - `GraphMixin` (torch only): graph models. `get_adj_mat(normalize, edges, symmetric)` gives a `SparseAdjacency` over users then items (items offset by the number of users): by default every training interaction in both directions; `edges=(users, items)` restricts it to some edges (e.g. edge dropout, one rating value, a sampled subgraph), `symmetric=False` keeps only user→item edges, and `normalize` divides each entry by the square roots of the degrees of its row and its column. `get_edge_index(edges, symmetric)` gives the same edges as a `(2, E)` tensor, for layers that take an edge index.
     - `KnowledgeAwareMixin` (numpy or torch): the single knowledge-graph mixin, over the first of the `loaders`; `get_item_kg_features()` gives item features, and the triples are tensors on the model's device (CPU for numpy models).
   - Superclasses are split by input data and backend, mixins by what combines with any of them (other input data, the training procedure); both only hold helpers and declarations generic enough for any model of their kind: `train_step` and `predict` always belong to the model. The training procedure is the model's `type` (`ModelType`), set by its superclass or by a procedure mixin, never by the model.
   - Shared building blocks live in `layers.py` (e.g. `MLP`), `modules.py` (e.g. `ItemFeatures`, a `LazyRows` keeping item features in memory or reading them per batch, and `AdversarialPerturbation`, which builds FGSM/MSAP perturbations of some tensors against a loss summed over batches, every row within L2 norm `eps`) and `losses.py`.
   - Class flags that are not hyperparameters must stay unannotated (e.g. `type`, `manual_optimization = True`), otherwise they become hyperparameters.
   - Declare hyperparameters as **class-level annotated attributes** – they are auto-wired from the config by `set_params()`:
     ```python
     class MyModel(Recommender):
         factors: int = 64
         lr: float = 0.001
     ```
   - Hyperparameters common to several models share one (abbreviated) name: `factors` (embedding size; `<part>_factors` for the parts of a model, e.g. NeuMF's `mf_factors`, `mlp_factors`), `lr` (learning rate; `<net>_lr` per network, e.g. IRGAN's `d_lr`, `g_lr`), `l_w` (L2 regularization of the weights/embeddings), `l_b` (of the biases), `l_<what>` for any other loss weight (e.g. `l_adv`, `l_cl`), `dropout` (drop probability, 0 disables it; `<where>_dropout`, e.g. `attn_dropout`, `node_dropout`, `mess_dropout`), `n_layers`, `n_heads`, `neg_samples` (negatives per positive), `weight_decay` (the optimizer's), `neighborhood` and `similarity` (neighborhood models).
   - Implement the steps the trainer of the model's type asks for (see Trainer Pattern), usually `train_step(self, batch, *args) -> float/Tensor`, and `predict`. Never write a trainer: trainers belong to the framework.
   - Optionally override `get_training_dataloader(batch_size)`.
   - Set `self.params_to_save` to list attributes that should be persisted as weights.

2. **Register** the model in `elliot/recommender/__init__.py` (its import there is what registers it: `parse_models` imports `elliot.recommender` only, and the `external/` package is not read).

## Trainer Pattern

`Trainer` (`elliot/hyperoptimization/trainer.py`) handles the full training loop, validation scheduling, early stopping (`EarlyStopping`, `elliot/hyperoptimization/early_stopping.py`), and result logging. Trainers belong to the framework and are generic: users extend recommenders, samplers, modular loaders and metrics (and register callbacks), never trainers. `get_trainer()` in `elliot/hyperoptimization/__init__.py` picks the trainer from the model's `type` (`ModelType`, its training procedure) only; there is no per-model trainer and no registry. The model only returns losses: loops, epochs, optimizer steps, validation and model selection are the trainer's.

| `ModelType` | Trainer | The model provides | Procedure |
|---|---|---|---|
| `TRADITIONAL` | `TraditionalTrainer` | `initialize()`; optional `estimate_bytes()` | a single build, no epochs, once checked that `estimate_bytes()` (if not None) fits in the memory budget (`require_memory`) |
| `ITERATIVE` | `Trainer` | `train_step(batch)` | numpy models updating themselves at every batch |
| `GRADIENT` | `GradientTrainer` | `train_step(batch)`, `optimizer`; optional `scheduler`, `manual_optimization` | zero_grad/backward/step of `optimizer` on the loss of `train_step` at every batch (`train_step` may return `(loss, inputs)`); with `manual_optimization`, `train_step` optimizes on its own; `scheduler` stepped after every epoch, pretraining ones included |
| `PRETRAIN` (`PretrainMixin`) | `PretrainTrainer` | in addition, `pretrain_step(batch)`; the `pretrain_epochs` hyperparameter comes with the mixin | `pretrain_epochs` epochs on `pretrain_step`, without validation, then `epochs` epochs as `GRADIENT` (e.g. AMF: BPR-MF, then APR) |
| `GAN` (`GANMixin`) | `GANTrainer` | `discriminator_step(batch)`, `generator_step(batch)`, optionally `discriminator_pretrain_step` / `generator_pretrain_step` (by default the training steps); `optimizer = {"discriminator": ..., "generator": ...}`; hyperparameters `d_steps`, `g_steps`, `d_pretrain_epochs`, `g_pretrain_epochs` come with the mixin | pretraining of the discriminator, then of the generator (on their pretraining steps), without validation; then at every batch `d_steps` discriminator steps and `g_steps` generator steps, each network with its own optimizer (e.g. IRGAN) |

- Procedure-specific logic stays in the trainer of the procedure, which overrides the methods of its superclass (e.g. `PhasedTrainer.train` pretrains, then calls `Trainer.train`; `GradientTrainer` keeps the best weights as a state dict), never as hooks in `Trainer`. The same holds for recommender superclasses.
- `Trainer` builds the training dataloader once (`_training_dataloader`): pretraining and training draw from the same one. A trainer declares what a batch does as data, `_steps`: a list of `(loss_fn, optimizer, repeats)` triples, run in order by the single loop, `Trainer._train_epoch` (the loss of a batch is the last one of its first triple). `_step(loss_fn, optimizer, batch)` runs one: the model updates itself computing `loss_fn(batch)` (`optimizer` None), or `GradientTrainer` steps the optimizer on it. Steps get the batch only: a model needing its position in the epoch counts it with `_per_epoch` (e.g. LogisticMF counts the events drawn, to update the items in the first half of the epoch and the users in the second).
- Pretraining (`PhasedTrainer.train`, which runs the `(label, epochs, steps)` of its `_pretrain_phases` through `_train_epoch`; `PretrainTrainer` and `GANTrainer` derive from it and only declare their `_pretrain_phases` and, `GANTrainer`, its `_steps`) is skipped with `meta.restore`. With `meta.save_pretrained` the trainer writes the model's state (`get_model_state()`, optimizers included) once pretrained, as `pretrained-weights-<name>` in `path_output_rec_weight`; `meta.load_pretrained: <path>` loads such a file (only weights saved by Elliot, of the same model, hyperparameters shaping the weights and fold) in place of the pretraining, so that the training starts as right after it (`TorchRecommender.set_model_state` keeps the optimizers' configured hyperparameters, e.g. the learning rate, taking only their state). Both need a trainer with a pretraining (`Trainer.pretrains`), and `load_pretrained` excludes `restore` and `save_pretrained`; model selection, early stopping and `best_iteration` only consider the training epochs. The loss of every pretraining epoch goes to the trend (`pretrain_epochs`, `pretrain_loss`, numbered apart from the training epochs) and to WandB (`pretrain/loss` over `pretrain/epoch`), not to disk.
- A new training procedure needs a new `ModelType`, a new generic trainer in the framework (not one tied to a model; deriving from `PhasedTrainer` if it pretrains) and, unless every model of a backend follows it, a mixin setting it (a plain `ABC` setting `type`: `AbstractRecommender.__init_subclass__` counts as procedure mixins the non-recommender bases setting `type`).
- At every evaluation (validation epochs and the final test), `Trainer.evaluate` also scores, on the same eval rows, the variants of the model named by `model.eval_variants()` (none by default): before each it calls `model.set_eval_variant(name)`, after it `set_eval_variant(None)` (even on error). The default `set_eval_variant` only sets `model.eval_variant`, which `predict` can read; a model overrides it, calling `super()`, to prepare a variant (e.g. AMF computes a perturbation of its embeddings) and drop it with None. `_cached` keeps separate values per variant. They take no part in model selection. The trainer writes nothing: its report carries their results as `<val|test>_variant_results` (`{variant: {k: {metric: value}}}`; for validation, those of the best epoch, averaged over the folds by `aggregate_val_folds_results`), and the validation metric of every variant at every epoch goes to the trend (`val_variant_metrics`, logged to WandB). `ResultHandler.save_variant_results` writes the test results apart, to `rec_cutoff_<k>_test_variant_results…` in `path_output_rec_performance`, with a row for each model that has variants and one per variant (`<model>-<variant>`) (e.g. AMF under SSAP/MSAP with `meta.eval_perturbations`).

## Device / GPU Selection

- `gpu: 0` in the YAML sets `CUDA_VISIBLE_DEVICES`.
- `device: mps|cpu|cuda` explicitly selects the torch device.
- Environment variable `ELLIOT_DEVICE=cuda|mps|cpu` is also honoured.
- Similarities (`Similarity` in `elliot/recommender/modules.py`, both similaripy and sklearn) are computed in row blocks (about 20, of at least 1024 rows, capped by the memory budget), by one of three backends (`Similarity._backend`: `similaripy`, `products`, `sklearn`); its memory/speed settings are instance attributes set in `__init__` (everything lives inside the class). similaripy only serves the top-k (`num_neighbors` set), excluding the row itself with `filter_cols`; keeping every neighbor, the similarities come from dense matrix products with similaripy's formulas (much faster), as do the euclidean distances (float64, as sklearn), with the top-k selected by `torch.topk`; `compute_rows(rows, dense=True)` returns them as an array. Sparse products go through `Similarity.sparse_dot`, which splits the rows among threads (scipy releases the GIL): the KNN `predict` uses it too. Models never decide where the matrix lives: they keep the `Similarity` as their `similarity_matrix`, call its `build()` in `initialize()` and read rows with `get_rows(rows, dense)` in `predict`; `l1_normalize` divides each row by its sum, `transpose` keeps the matrix transposed (`ItemKNN`, which multiplies by its `matrix`).
- Memory: `elliot/utils/__init__.py` holds the memory budget (`memory_budget()`, half the available RAM) and `require_memory(needed, what, hint)`, which raises a `MemoryError` with a uniform message (sizes by `format_bytes`). `LazyRows` (`elliot/recommender/modules.py`) is the base of the matrices that may not fit whole (`Similarity`, `ItemFeatures`): subclasses give `estimate_bytes`, `compute_matrix` and `description`; `build()` keeps the whole matrix as `matrix` if it fits, otherwise logs and leaves its rows to be computed when requested (a matrix with `by_rows` False, e.g. a transposed `Similarity`, must fit, or `build()` raises). Listed in `params_to_save`, a `LazyRows` attribute of a numpy model saves and restores its `matrix` (None if computed on demand). Tests set the budget by patching `psutil.virtual_memory`.
- Auto-detection order: CUDA → MPS → CPU (`elliot/utils/device.py::_auto_device()`).
- Training batches: every sampler builds whole batches at once (`sample(indices)`, tensor ops, no per-sample path and no worker processes) on the consuming model's device (CPU for numpy models), served by a torch `DataLoader` (`batch_size=None`) that uses the sampler itself both as its torch `Sampler` (one index tensor per batch, after `set_batching`) and as its dataset (`sampler[indices]` → `sample(indices)`); see `build_dataloader` in `elliot/dataset/samplers/base_data.py`. Samplers derive from `InteractionSampler`, `SessionSampler` or `SideInfoSampler` (`elliot/dataset/samplers/base_sampler.py`) and register the tensors `sample` reads with `_register_state`.

## Data Format

Interaction files are tab-separated: `user_id\titem_id\trating`. The placeholder `{0}` in `dataset_path` is replaced with the `dataset` field value:
```yaml
data_config:
  dataset_path: ../data/{0}/dataset.tsv
```
Datasets live in `data/<dataset_name>/`.

## Evaluation & Metrics

Metrics listed under `evaluation.simple_metrics` are computed at every cutoff in `evaluation.cutoffs`. The `validation_metric` (e.g. `nDCG@10`) **must** be present in `simple_metrics` and its cutoff **must** be in `cutoffs`; violations raise exceptions at startup.

The evaluation protocol lives in `evaluation.protocol` and is shared by every model of the experiment:
- `target: all|first|last|random|successive` decides what each eval row predicts (default: `last` if any model is SESSION_ONLY, `all` otherwise; validation uses `last` unless `all`). SESSION_ONLY models allow only `last|random|successive`; SESSION_ONLY mixed with other models allows only `last`, with `test_splitting: {strategy: temporal_holdout, leave_n_out: 1}`. Rules live in `ExperimentConfig.validate_evaluation_target()`.
- `negative_sampling` (optional) only decides the candidates (targets + sampled negatives per user); absent means full ranking.
- `mask_seen` (default `true`) excludes already-seen items from full-ranking recommendations.
- `user_filter: {path, id_space: public|private, reader}` (optional) restricts evaluation to the users listed in `path`.

Fields set at their old location (`evaluation.target`, top-level `negative_sampling`, …) raise an error pointing to the new one.

The protocol lives in `elliot/evaluation/protocol/`, not in `DataSet` (which only holds a fold's train/eval data):
- `EvalProtocol` (one per fold) builds and caches the eval rows (`EvalTargets`, ground truth and user filter applied) per session strategy, and samples the negatives (`NegativeSampler`) once per fold, so every model of the fold is scored on the same rows and negatives. `prepare_protocols(config, val_data, main_data)`, called once in `run.py` right after `DataSetLoader.build()`, attaches it to each fold's `DataSet` as `dataset.protocol` (the dataset only hosts it and never imports `evaluation`; reading `protocol` before preparation raises a `RuntimeError`). A test fold standing in for missing validation folds is prepared once.
- `EvalProtocol.get_eval_dataloader(batch_size, session_strategy)` wraps the cached `NegEvalDataset`/`FullEvalDataset` of that strategy in a dataloader (its dataset carries its rows, `dataloader.dataset.rows`).
- At every evaluation the trainer requests that dataloader from `dataset.protocol` (with its eval batch size and the model's session strategy) and `collect(model, dataloader, protocol, k)` (`elliot/evaluation/protocol/collector.py`) scores only its rows, returning a `CollectedRecs` (recs, ground truth, row→owner map) that `Evaluator.eval()` consumes as is. `SequentialRecommender`s also receive each row's context sequence (`user_seq`, `seq_len`), built by the collector from the eval rows.

## Testing

```bash
pytest tests/
```

`tests/__init__.py` provides `test_path` and `generate_param_combinations()`; each test package's `__init__.py` (`tests/data`, `tests/evaluation`, `tests/hyperoptimization`, ...) holds its data paths and its `params_<component>_fail` cases.

## WandB Integration

Add a `wandb:` block (see `config_files/test_wandb.yaml`). `elliot/utils/wandb_logger.py` holds the whole integration: `run_experiment` runs inside `wandb_logger.tracking(config, config_path)`, which resolves the mode, logs in (online: connectivity check, `WANDB_API_KEY` from the environment or a `.env` file) and groups the runs of the experiment; on success it logs a summary run comparing the best test results of every model, and in any case it resets the tracking state. Every configuration trained on a test fold gets its own run (`log_trial`, called by `ModelCoordinator.run`), with its training/validation trends averaged over the validation folds: every trial of a search and, as in WarpRec (where a fixed configuration is a one-sample search), the single configuration of a model with fixed hyperparameters (named `fixed`).

