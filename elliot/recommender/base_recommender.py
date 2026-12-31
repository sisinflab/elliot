from typing import Callable, Dict, List, Tuple, Optional, Union, Any, no_type_check
import random
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod

from elliot.dataset import FoldSideInfo, Interactions, Sessions
from elliot.dataset.modular_loaders.formats import EmbeddingPayload
from elliot.dataset.samplers import CombinedDataLoader
from elliot.namespace import RecommenderConfig, recommender_config_class, requires_hyperopt
from elliot.recommender.init import zeros_init
from elliot.recommender.layers import SparseAdjacency
from elliot.recommender.modules import LazyRows
from elliot.utils import logging
from elliot.utils.device import get_device
from elliot.utils.enums import EntityAxis, ModelType, SamplerType
from elliot.utils.registry import sampler_registry
from elliot.utils.read import Reader
from elliot.utils.write import Writer


class AbstractRecommender(ABC):
    type: ModelType
    sampler_config: dict = {}
    side_info_sampler_config: dict = {}
    loaders: List[str] = []

    def __init__(
        self,
        model_config: Union[RecommenderConfig, dict],
        seed: int,
        interactions: Interactions,
        side_info: Optional[FoldSideInfo] = None,
        *args,
        **kwargs
    ):
        """Build the model on the training interactions of a fold.

        Args:
            model_config (RecommenderConfig | dict): The hyperparameters, as the model's
                configuration (`recommender_config_class`) or as a dict of its fields,
                validated into one (so a model can be built by hand as from a
                configuration file).
            seed (int): The random seed.
            interactions (Interactions): The training interactions.
            side_info (FoldSideInfo, optional): The side information of the fold, for
                the models declaring `loaders`.

        Raises:
            ValueError: If a hyperparameter is a search space (a list): a model is
                built with fixed values, a search is the job of the hyperparameter
                optimization.
        """
        if isinstance(model_config, dict):
            model_config = recommender_config_class(type(self))(**model_config)
        if requires_hyperopt(model_config):
            raise ValueError(f"{self.__class__.__name__} is built with fixed hyperparameters, "
                             f"not search spaces (lists): search them with a hyperparameter "
                             f"optimization (`meta.hyper_opt_alg`).")

        self._interactions = interactions
        self._side_info = side_info
        self._seed = seed
        self._users, self._items = interactions.get_users_items()
        self._num_users, self._num_items = interactions.dims
        self.transactions = interactions.transactions

        self.logger = logging.get_logger_model(self.__class__.__name__)

        self.reader = Reader()
        self.writer = Writer()

        self.model_config = model_config
        self.params_list = []

        # The evaluation variant `predict` scores as (`set_eval_variant`); None for the model itself
        self.eval_variant: Optional[str] = None

        self.set_seed(seed)
        self.set_params(self.model_config)

        missing = [
            name for name in self.loaders if self._side_info is None or name not in self._side_info
        ]
        if missing:
            raise KeyError(
                f"{self.__class__.__name__} declares `loaders` entries not present in "
                f"the dataset's side information: {missing}."
            )

        self.model_config.name = self.name

    def __init_subclass__(cls, **kwargs):
        """Add to the annotations of the subclass the hyperparameters it
        inherits from the other recommenders and from its mixins, so it declares
        only its own. A model follows a single training procedure, so it lists at most
        one procedure mixin (`PretrainMixin`, `GANMixin`)."""
        super().__init_subclass__(**kwargs)

        # The procedure mixins: the bases setting the type that are neither recommenders
        # nor torch's modules (whose `type` is a method)
        procedures = [
            base.__name__ for base in cls.__mro__
            if "type" in vars(base) and not issubclass(base, (AbstractRecommender, nn.Module))
        ]
        if len(procedures) > 1:
            raise TypeError(f"{cls.__name__} lists several training procedures "
                            f"({', '.join(procedures)}): a model follows a single one.")

        annotations = dict(cls.__dict__.get("__annotations__", {}))
        for base in cls.__mro__[1:]:
            # Every base but this class and torch's modules (whose annotations are not hyperparameters)
            if base is AbstractRecommender or (
                issubclass(base, nn.Module) and not issubclass(base, AbstractRecommender)
            ):
                continue
            for name, hint in base.__dict__.get("__annotations__", {}).items():
                if not name.startswith("_"):
                    annotations.setdefault(name, hint)
        cls.__annotations__ = annotations

    @property
    def name(self):
        return self.__class__.__name__

    @property
    def seed(self) -> int:
        """The random seed the model was built with."""
        return self._seed

    @property
    def name_param(self):
        """The name of the model with all it's parameters."""
        name = ""
        for ann, _ in self.__class__.__annotations__.items():
            value = getattr(self, ann, None)
            if isinstance(value, float):
                name += f"_{ann}={value:.4f}"
            else:
                name += f"_{ann}={value}"
        return name

    @property
    def run_name(self) -> str:
        """The name of the trained model, which its output files (weights,
        recommendations) and results carry: its name, its seed, epochs and batch sizes,
        its hyperparameters."""
        model_config = self.model_config
        base = "_".join(
            str(k) + "=" + str(v).replace(".", "$")
            for k, v in {
                "seed": self.seed,
                "epochs": model_config.epochs,
                "batch_size": model_config.batch_size,
                "eval_batch_size": model_config.eval_batch_size or model_config.batch_size
            }.items()
        )
        return self.name + f"_{base}" + self.name_param

    def checkpoint(self) -> Dict[str, Any]:
        """The checkpoint of the model, as Elliot writes it: its state
        (`get_model_state()`) with the public ids of the users and items it was trained
        on, so that `load_checkpoint` can check that they index the same rows.

        Returns:
            Dict[str, Any]: The checkpoint.
        """
        users, items = getattr(self, "_users", None), getattr(self, "_items", None)
        if users is None or items is None:
            return self.get_model_state()
        # Python values only, which torch loads with `weights_only` (numpy scalars it refuses)
        return {"state": self.get_model_state(), "users": np.asarray(users).tolist(), "items": np.asarray(items).tolist()}

    def load_checkpoint(self, checkpoint: Dict[str, Any], source: str = "the checkpoint"):
        """Take the state of a checkpoint (`checkpoint`), once checked that it was
        trained on the same users and items, in the same order: otherwise its rows
        would score other users and items. A bare state (written without the ids) is
        loaded as it is.

        Args:
            checkpoint (Dict[str, Any]): The checkpoint.
            source (str): Where the checkpoint comes from, for the error message.

        Raises:
            ValueError: If the checkpoint was trained on other users or items.
        """
        if isinstance(checkpoint, dict) and set(checkpoint) == frozenset({"state", "users", "items"}):
            for kind, ids in (("users", getattr(self, "_users", None)), ("items", getattr(self, "_items", None))):
                if ids is not None and list(checkpoint[kind]) != np.asarray(ids).tolist():
                    raise ValueError(
                        f"{source} was trained on other {kind} than {self.name} on this fold: load "
                        f"weights trained on the same data, filtering and splitting (validation "
                        f"splitting included, since a model is trained without its validation set)."
                    )
            checkpoint = checkpoint["state"]
        self.set_model_state(checkpoint)

    @abstractmethod
    def set_seed(self, seed: int):
        raise NotImplementedError()

    def set_params(self, params: RecommenderConfig):
        self.logger.info("Loading parameters")

        for name, val in params.model_dump().items():
            if name in self.__class__.__annotations__:
                setattr(self, name, val)
                self.logger.info(f"Parameter '{name}' set to {val}")
                self.params_list.append(name)

    @abstractmethod
    def get_model_state(self):
        raise NotImplementedError()

    @abstractmethod
    def set_model_state(self, checkpoint):
        raise NotImplementedError()

    @abstractmethod
    def get_training_dataloader(self, batch_size):
        raise NotImplementedError()

    @no_type_check
    @abstractmethod
    def predict(self, *args, item_indices=None, **kwargs):
        raise NotImplementedError()

    def eval_variants(self) -> List[str]:
        """The names of the variants of the model evaluated, besides the model itself,
        at every evaluation (e.g. the model under an adversarial perturbation). The
        evaluator scores each after `set_eval_variant(name)`, then calls
        `set_eval_variant(None)`.

        Returns:
            List[str]: The names of the variants; none by default.
        """
        return []

    def set_eval_variant(self, name: Optional[str]):
        """Make `predict` score as the variant `name` (one of `eval_variants()`), or as
        the model itself with None. Override it, calling `super()`, to prepare a
        variant (e.g. compute a perturbation) or to drop what it prepared.

        Args:
            name (Optional[str]): The name of the variant, or None.
        """
        self.eval_variant = name

    def _check_sampler(self, allowed_types, config: Optional[dict] = None):
        config = self.sampler_config if config is None else config
        try:
            sampler_name = config.pop("name")
        except KeyError:
            raise ValueError(
                f"Sampler name is not specified for {self.__class__.__name__}. "
                f"Please provide a valid 'name' field in the sampler configuration."
            )
        sampler_class = sampler_registry.get_class(sampler_name)
        if not isinstance(allowed_types, tuple):
            allowed_types = (allowed_types,)
        if sampler_class.type not in allowed_types:
            raise ValueError(
                f"Sampler '{sampler_name}' is not compatible with {self.__class__.__name__}. "
                f"Please use a sampler of type {'or '.join([t.name for t in allowed_types])}."
            )
        return sampler_name

    def _check_for_side_info_dataloader(
        self,
        dataloader: DataLoader,
        batch_size: int
    ) -> Union[DataLoader, CombinedDataLoader]:
        """Wrap `dataloader` together with a second one built from
        `self.side_info_sampler_config`, when the model declares one.

        This is how side information (e.g. a knowledge graph) gets its own,
        entirely independent sampler instead of being folded into the
        interaction sampler producing `dataloader`: the two are sampled, batched
        and cached separately, and only zipped together (via
        `CombinedDataLoader`) into the combined batch a model's `train_step` sees.

        Args:
            dataloader (DataLoader): The (already built) primary training dataloader.
            batch_size (int): Batch size for the side-information dataloader.

        Returns:
            Union[DataLoader, CombinedDataLoader]: The unwrapped `dataloader`,
                or a `CombinedDataLoader` pairing it with the side-information dataloader.
        """
        if not self.side_info_sampler_config:
            return dataloader

        side_info_sampler_config = dict(self.side_info_sampler_config)
        sampler_name = self._check_sampler(
            allowed_types=SamplerType.SIDE_INFO,
            config=side_info_sampler_config
        )
        side_info_dataloader = self._side_info.get_dataloader(
            sampler_name=sampler_name,
            batch_size=batch_size,
            seed=self._seed,
            # Batches stay on CPU for a model without a torch device
            device=getattr(self, "_device", None),
            **side_info_sampler_config
        )
        return CombinedDataLoader(dataloader, side_info_dataloader)


class NumpyRecommender(AbstractRecommender):
    type = ModelType.ITERATIVE

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        side_info: Optional[FoldSideInfo] = None,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, side_info, *args, **kwargs)
        self.modules = []
        self.bias = []
        self.params_to_save = []

    def set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)

    def apply(self, init_func, **kwargs):
        for m in self.modules:
            if any(m is x for x in self.bias):
                zeros_init(m)
            else:
                init_func(m, **kwargs)

    def get_model_state(self):
        state = {}
        for p in self.params_to_save:
            value = getattr(self, p)
            # Of a matrix built if it fits in memory, the matrix built (None if not)
            if isinstance(value, LazyRows):
                value = value.matrix
            # Arrays and sparse matrices are stored as torch tensors, numpy scalars as
            # Python ones: loadable with `weights_only=True`, as numpy objects are not
            if isinstance(value, np.generic):
                value = value.item()
            elif isinstance(value, np.ndarray) and value.dtype != object:
                value = torch.from_numpy(value)
            elif sp.issparse(value) and value.nnz == 0:
                # An empty CSR tensor fails torch's checks on loading: an empty COO does not
                value = torch.sparse_coo_tensor(
                    torch.zeros((2, 0), dtype=torch.int64),
                    torch.zeros(0, dtype=torch.from_numpy(np.empty(0, dtype=value.dtype)).dtype),
                    size=value.shape
                )
            elif sp.issparse(value):
                value = value.tocsr()
                value = torch.sparse_csr_tensor(
                    torch.from_numpy(value.indptr),
                    torch.from_numpy(value.indices),
                    torch.from_numpy(value.data),
                    size=value.shape
                )
            state[p] = value
        return state

    def set_model_state(self, checkpoint):
        for k, v in checkpoint.items():
            if k not in self.params_to_save:
                continue
            if isinstance(v, Tensor) and v.layout == torch.sparse_csr:
                v = sp.csr_matrix(
                    (v.values().numpy(), v.col_indices().numpy(), v.crow_indices().numpy()),
                    shape=tuple(v.shape)
                )
            elif isinstance(v, Tensor) and v.layout == torch.sparse_coo:
                row, col = v.coalesce().indices().numpy()
                v = sp.csr_matrix((v.coalesce().values().numpy(), (row, col)), shape=tuple(v.shape))
            elif isinstance(v, Tensor):
                v = v.numpy()
            current = getattr(self, k, None)
            if isinstance(current, LazyRows):
                current.matrix = v
            else:
                setattr(self, k, v)

    def get_training_dataloader(self, batch_size):
        if self.sampler_config:
            sampler_name = self._check_sampler(
                allowed_types=SamplerType.INTERACTIONS
            )
            dataloader = self._interactions.get_dataloader(
                sampler_name=sampler_name,
                batch_size=batch_size,
                seed=self._seed,
                **self.sampler_config
            )
            return self._check_for_side_info_dataloader(dataloader, batch_size)
        # Without a sampler, one step per epoch: a list, since it is iterated every epoch
        return [None]

    @abstractmethod
    def predict(self, user_indices, item_indices=None, **kwargs):
        raise NotImplementedError()


class TraditionalRecommender(NumpyRecommender):
    """Base class for numpy/scipy models built once, by `initialize()`, without
    gradient training. Before building, the trainer checks that the memory the
    model may estimate (`estimate_bytes`) fits in the memory budget. Matrices
    too large to be always kept whole (e.g. a `Similarity`) are `LazyRows`,
    which decide on their own whether to keep them or compute their rows.
    """

    type = ModelType.TRADITIONAL

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        side_info: Optional[FoldSideInfo] = None,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, side_info, *args, **kwargs)
        self.similarity_matrix = None
        self._train = self._interactions.sparse_ratings
        self._implicit_train = self._interactions.sparse

    def get_training_dataloader(self, batch_size):
        for _ in range(1):
            yield None

    @abstractmethod
    def initialize(self):
        raise NotImplementedError()

    def estimate_bytes(self) -> Optional[int]:
        """Estimate the memory `initialize()` needs, if known.

        Returns:
            Optional[int]: The bytes, None if not estimated.
        """
        return None


class TorchRecommender(nn.Module, AbstractRecommender):
    """Base class for PyTorch models. How they are trained depends on their `type`,
    by default `ModelType.GRADIENT`: the trainer optimizes them with `self.optimizer`
    on the loss `train_step` returns, unless `manual_optimization` is set (then
    `train_step` optimizes the model itself and returns the loss), and steps
    `self.scheduler`, if set, after every epoch. A model trained otherwise lists
    the mixin of its procedure before this class (`PretrainMixin`, `GANMixin`),
    which sets its `type` and declares the steps its trainer asks for.
    """

    type = ModelType.GRADIENT
    manual_optimization = False
    scheduler = None

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        side_info: Optional[FoldSideInfo] = None,
        *args,
        **kwargs
    ):
        AbstractRecommender.__init__(self, model_config, seed, interactions, side_info, *args, **kwargs)
        super(TorchRecommender, self).__init__()
        self.bias = []
        self._device = get_device()

        # Values computed once while evaluating, emptied when switching to training
        self._eval_cache = {}
        # Values computed once per training epoch, emptied when switching to training
        self._epoch_cache = {}

    def set_seed(self, seed: int):
        """Set random seed for reproducibility.

        Args:
            seed (int): The seed value to be used.
        """
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def apply(self, init_func, **kwargs):
        for m in self.modules():
            if any(m is x for x in self.bias):
                zeros_init(m)
            else:
                init_func(m, **kwargs)

    def get_model_state(self):
        if isinstance(self.optimizer, dict):
            optimizer_state = {name: o.state_dict() for name, o in self.optimizer.items()}
        else:
            optimizer_state = self.optimizer.state_dict()
        return {
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": optimizer_state
        }

    def set_model_state(self, checkpoint):
        """Load the weights and the optimizers' state of a checkpoint (`get_model_state`).
        The optimizers keep their hyperparameters (e.g. the learning rate), the ones
        of the configuration: a checkpoint saved with other ones (e.g. pretrained
        weights, see `meta.load_pretrained`) only gives their state."""
        self.load_state_dict(checkpoint["model_state_dict"])
        optimizer_state = checkpoint["optimizer_state_dict"]
        if isinstance(self.optimizer, dict):
            for name, state in optimizer_state.items():
                self._load_optimizer_state(self.optimizer[name], state)
        else:
            self._load_optimizer_state(self.optimizer, optimizer_state)

    @staticmethod
    def _load_optimizer_state(optimizer: torch.optim.Optimizer, state: dict):
        """Load the state of an optimizer, keeping its hyperparameters."""
        hyperparameters = [{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]
        optimizer.load_state_dict(state)
        for group, kept in zip(optimizer.param_groups, hyperparameters):
            group.update(kept)

    def get_training_dataloader(self, batch_size):
        sampler_name = self._check_sampler(
            allowed_types=SamplerType.INTERACTIONS
        )
        dataloader = self._interactions.get_dataloader(
            sampler_name=sampler_name,
            batch_size=batch_size,
            seed=self._seed,
            device=self._device,
            **self.sampler_config
        )
        return self._check_for_side_info_dataloader(dataloader, batch_size)

    def train(self, mode: bool = True):
        """Set the training mode, emptying the caches when switching to training: the
        weights will change, and the trainer switches at the start of every epoch."""
        super().train(mode)

        if mode:
            self._eval_cache.clear()
            self._epoch_cache.clear()
        return self

    def _cached(self, name: str, compute: Callable[[], Any]) -> Any:
        """The value of `compute()`, computed once while evaluating (and kept until
        the model switches to training), every time while training.

        Args:
            name (str): The name the value is cached under.
            compute (Callable[[], Any]): Computes the value.

        Returns:
            Any: The value.
        """
        if self.training:
            return compute()

        # Every evaluation variant has values of its own
        key = (name, self.eval_variant)
        if key not in self._eval_cache:
            with torch.no_grad():
                self._eval_cache[key] = compute()
        return self._eval_cache[key]

    def _per_epoch(self, name: str, compute: Callable[[], Any]) -> Any:
        """The value of `compute()`, computed once per training epoch (e.g. a graph
        resampled at every epoch): the trainer switches the model to training at
        the start of every epoch, which empties it.

        Args:
            name (str): The name the value is kept under.
            compute (Callable[[], Any]): Computes the value.

        Returns:
            Any: The value.
        """
        if name not in self._epoch_cache:
            self._epoch_cache[name] = compute()
        return self._epoch_cache[name]

    def _dense_rows(self, matrix: sp.spmatrix, rows: Tensor) -> Tensor:
        """Some rows of a sparse matrix (e.g. the users' interactions), dense on the device.

        Args:
            matrix (sp.spmatrix): The sparse matrix.
            rows (Tensor): The row indices.

        Returns:
            Tensor: The float32 rows, shape `(len(rows), matrix.shape[1])`.
        """
        dense = matrix[rows.cpu().numpy()].toarray().astype(np.float32)
        return torch.from_numpy(dense).to(self._device)

    @staticmethod
    def _padded_rows(matrix: sp.spmatrix, padding: int) -> Tuple[np.ndarray, np.ndarray]:
        """The non-zero entries of each row of a sparse matrix (e.g. the items of each
        user), left-aligned and padded to the longest row.

        Args:
            matrix (sp.spmatrix): The sparse matrix.
            padding (int): The column of the padding entries, whose value is 0.

        Returns:
            Tuple[np.ndarray, np.ndarray]: The `(n_rows, longest_row)` int64 columns
                and float32 values.
        """
        matrix = matrix.tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()

        lengths = np.diff(matrix.indptr)
        rows = np.repeat(np.arange(matrix.shape[0]), lengths)
        positions = np.arange(matrix.nnz) - matrix.indptr[rows]

        columns = np.full((matrix.shape[0], lengths.max(initial=0)), padding, dtype=np.int64)
        values = np.zeros(columns.shape, dtype=np.float32)
        columns[rows, positions] = matrix.indices
        values[rows, positions] = matrix.data
        return columns, values

    @abstractmethod
    def predict(self, user_indices, item_indices=None, **kwargs):
        raise NotImplementedError()


class ContextRecommender(TorchRecommender):
    """Base class for feature-based (context-aware) models, scoring a (user, item)
    pair from its features, grouped in fields: the user, the item, and one field
    per user- or item-indexed `EmbeddingPayload` of their `loaders`, whose values
    weight the features.

    Every feature has an embedding (`feature_embedding`) and a first-order weight
    (`first_order`). The features of a pair are those of its user and its item,
    padded to the same number by a padding feature, with neither.
    """

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        side_info: FoldSideInfo,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, side_info, *args, **kwargs)

        # The fields: the user and the item, then the features of the loaders
        user_fields = [sp.identity(self._num_users, dtype=np.float32, format="csr")]
        item_fields = [sp.identity(self._num_items, dtype=np.float32, format="csr")]
        for name in self.loaders:
            entity_axis = self._side_info.get_loader(name).entity_axis
            for key, payload in self._side_info.get(name).items():
                if not isinstance(payload, EmbeddingPayload):
                    continue
                if entity_axis.get(key) is EntityAxis.USER:
                    user_fields.append(payload.to_sparse())
                elif entity_axis.get(key) is EntityAxis.ITEM:
                    item_fields.append(payload.to_sparse())

        self.n_fields = len(user_fields) + len(item_fields)
        n_user_features = sum(f.shape[1] for f in user_fields)
        self.n_features = n_user_features + sum(f.shape[1] for f in item_fields)

        # The features of each user and item: indices, values and fields
        self._user_features = self._build_features(user_fields, 0, 0)
        self._item_features = self._build_features(item_fields, n_user_features, len(user_fields))

        # Embeddings and first-order weights, none for the padding feature
        self.feature_embedding = nn.Embedding(self.n_features + 1, self.factors, padding_idx=self.n_features)
        self.first_order = nn.Embedding(self.n_features + 1, 1, padding_idx=self.n_features)
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.bias = [self.first_order]

    def _build_features(
        self, fields: List[sp.spmatrix], offset: int, first_field: int
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Lay out the features of the users (or of the items), one row each.

        Args:
            fields (List[sp.spmatrix]): The features of each field, one row per user (or item).
            offset (int): The index of the first feature of the first field.
            first_field (int): The index of the first field.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: The indices, values and fields of each
                row's features, padded with the padding feature, on the device.
        """
        matrix = sp.hstack(fields, format="csr")
        columns, values = self._padded_rows(matrix, padding=matrix.shape[1])

        features = np.append(np.arange(matrix.shape[1]) + offset, self.n_features)
        field_ids = np.repeat(np.arange(len(fields)) + first_field, [f.shape[1] for f in fields])
        field_ids = np.append(field_ids, first_field)

        return (
            torch.as_tensor(features[columns], device=self._device),
            torch.as_tensor(values, device=self._device),
            torch.as_tensor(field_ids[columns], device=self._device)
        )

    def _pair_features(self, users: Tensor, items: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """The indices, values and fields of the features of each (user, item) pair,
        shape `(batch, n_slots)` each."""
        users, items = users.to(self._device), items.to(self._device)
        return tuple(
            torch.cat([user_part[users], item_part[items]], dim=1)
            for user_part, item_part in zip(self._user_features, self._item_features)
        )

    def feature_embeddings(self, users: Tensor, items: Tensor) -> Tensor:
        """The embeddings of the features of each pair, weighted by their values.

        Args:
            users (Tensor): User indices, shape `(batch,)`.
            items (Tensor): Item indices, shape `(batch,)`.

        Returns:
            Tensor: The embeddings, shape `(batch, n_slots, factors)`, zero for padding.
        """
        features, values, _ = self._pair_features(users, items)
        return self.feature_embedding(features) * values.unsqueeze(-1)

    def field_embeddings(self, users: Tensor, items: Tensor) -> Tensor:
        """The embedding of each field of each pair: the mean of its weighted
        feature embeddings.

        Args:
            users (Tensor): User indices, shape `(batch,)`.
            items (Tensor): Item indices, shape `(batch,)`.

        Returns:
            Tensor: The embeddings, shape `(batch, n_fields, factors)`.
        """
        features, values, fields = self._pair_features(users, items)
        embeddings = self.feature_embedding(features) * values.unsqueeze(-1)

        # Which field each feature belongs to, none for padding
        membership = F.one_hot(fields, self.n_fields) * (features != self.n_features).unsqueeze(-1)
        membership = membership.float()

        sums = torch.einsum("bsf,bsd->bfd", membership, embeddings)
        return sums / membership.sum(dim=1).clamp(min=1).unsqueeze(-1)

    def linear_term(self, users: Tensor, items: Tensor) -> Tensor:
        """The first-order term of each pair: the global bias plus the weights of
        its features, weighted by their values.

        Args:
            users (Tensor): User indices, shape `(batch,)`.
            items (Tensor): Item indices, shape `(batch,)`.

        Returns:
            Tensor: The terms, shape `(batch,)`.
        """
        features, values, _ = self._pair_features(users, items)
        return (self.first_order(features).squeeze(-1) * values).sum(dim=1) + self.global_bias


class SequentialRecommender(TorchRecommender):
    """Base class for sequential/session-based models."""

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        sessions: Sessions,
        side_info: Optional[FoldSideInfo] = None,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, side_info, *args, **kwargs)
        self._sessions = sessions
        self._session_strategy = self.model_config.meta.session_strategy

    def get_training_dataloader(self, batch_size):
        sampler_name = self._check_sampler(
            allowed_types=SamplerType.SEQUENTIAL
        )
        dataloader = self._sessions.get_dataloader(
            sampler_name=sampler_name,
            batch_size=batch_size,
            seed=self._seed,
            device=self._device,
            strategy=self._session_strategy,
            **self.sampler_config
        )
        return dataloader

    @staticmethod
    def _gather_indexes(output: Tensor, gather_index: Tensor) -> Tensor:
        """Gather one position per batch row out of a sequence of hidden states.

        Args:
            output (Tensor): Hidden states, shape `(batch, seq_len, dim)`.
            gather_index (Tensor): Position to gather per row, shape `(batch,)`.

        Returns:
            Tensor: The gathered hidden states, shape `(batch, dim)`.
        """
        index = gather_index.view(-1, 1, 1).expand(-1, 1, output.size(-1))
        return output.gather(1, index).squeeze(1)

    @staticmethod
    def _gather_multi_indexes(output: Tensor, gather_index: Tensor) -> Tensor:
        """Gather several positions per batch row out of a sequence of hidden states.

        Args:
            output (Tensor): Hidden states, shape `(batch, seq_len, dim)`.
            gather_index (Tensor): Positions to gather per row, shape `(batch, k)`.

        Returns:
            Tensor: The gathered hidden states, shape `(batch, k, dim)`.
        """
        index = gather_index.unsqueeze(-1).expand(-1, -1, output.size(-1))
        return output.gather(1, index)

    @staticmethod
    def _pad_to_length(seq: Tensor, length: int, padding_value: int) -> Tensor:
        """Right-pad (or truncate) a left-aligned, batch-first sequence tensor to
        exactly `length` columns.

        `EvalTargets.get_eval_context` only pads a batch up
        to its own longest sequence, which can be narrower than a model's
        `max_seq_len` (e.g. every sequence in a small evaluation batch is short).
        Models built around a fixed-width window (e.g. Caser's convolutions, or a
        precomputed causal mask) need the width padded back out to `max_seq_len`
        before use.

        Args:
            seq (Tensor): Left-aligned sequences, shape `(batch, seq_len)`.
            length (int): Target width.
            padding_value (int): Fill value for the added columns.

        Returns:
            Tensor: `seq`, padded (or truncated) to shape `(batch, length)`.
        """
        width = seq.size(1)
        if width == length:
            return seq
        if width > length:
            return seq[:, :length]
        pad = seq.new_full((seq.size(0), length - width), padding_value)
        return torch.cat([seq, pad], dim=1)

    @abstractmethod
    def predict(self, user_seq, seq_len, item_indices=None, *args, **kwargs):
        raise NotImplementedError()


class PretrainMixin(ABC):
    """Mixin of torch models trained with a loss before another (`ModelType.PRETRAIN`,
    e.g. AMF: BPR-MF, then APR): `pretrain_epochs` epochs on `pretrain_step`, without
    validation, then `epochs` epochs on `train_step`, among which the best is selected.
    """

    type = ModelType.PRETRAIN

    # Hyperparameters
    pretrain_epochs: int = 0

    @abstractmethod
    def pretrain_step(self, batch, *args):
        """The loss of a pretraining batch, optimized by `self.optimizer` (as `train_step`)."""
        raise NotImplementedError()


class GANMixin(ABC):
    """Mixin of torch models made of a discriminator and a generator trained in turn
    (`ModelType.GAN`, e.g. IRGAN), each with its own optimizer: `self.optimizer` is
    `{"discriminator": ..., "generator": ...}`. The trainer steps both, so the model
    cannot set `manual_optimization`.

    The discriminator is pretrained for `d_pretrain_epochs` epochs, then the generator
    for `g_pretrain_epochs`, without validation, on their pretraining steps (by
    default their training steps); then, at every batch, the discriminator takes
    `d_steps` steps and the generator `g_steps`.
    """

    type = ModelType.GAN

    # Hyperparameters
    d_steps: int = 1
    g_steps: int = 1
    d_pretrain_epochs: int = 0
    g_pretrain_epochs: int = 0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if getattr(cls, "manual_optimization", False):
            raise TypeError(f"{cls.__name__} cannot set `manual_optimization`: the trainer "
                            f"steps the optimizers of its discriminator and generator.")

    @abstractmethod
    def discriminator_step(self, batch, *args):
        """The loss of the discriminator on a batch, optimized by its optimizer."""
        raise NotImplementedError()

    @abstractmethod
    def generator_step(self, batch, *args):
        """The loss of the generator on a batch, optimized by its optimizer."""
        raise NotImplementedError()

    def discriminator_pretrain_step(self, batch, *args):
        """The loss of the discriminator on a pretraining batch: by default, its training one."""
        return self.discriminator_step(batch, *args)

    def generator_pretrain_step(self, batch, *args):
        """The loss of the generator on a pretraining batch: by default, its training one."""
        return self.generator_step(batch, *args)


class GraphMixin(ABC):
    """Mixin of torch models on the user-item graph: users then items as nodes (items
    offset by the number of users), the interactions as edges, given as a sparse
    adjacency (`get_adj_mat`) or an edge index (`get_edge_index`).
    """

    def propagate_embeddings(self) -> Tuple[Tensor, Tensor]:
        """Retrieve the propagate user and item embeddings.

        Subsequent calls will return the cached values, speeding up the
        evaluation process.

        Returns:
            Tuple[Tensor, Tensor]: (User Embeddings, Item Embeddings)
        """
        return self._cached("propagate_embeddings", self.forward)

    def get_edge_index(
        self,
        edges: Optional[Tuple[Any, Any]] = None,
        symmetric: bool = True
    ) -> Tensor:
        """Get user-item edges as an edge index over the nodes of users and items
        (users first, then items, offset by the number of users).

        Args:
            edges (Optional[Tuple[Any, Any]]): The user and item indices of the
                edges (arrays or tensors), e.g. a subset of the training
                interactions. Defaults to None, every training interaction.
            symmetric (bool): Whether to add the item-user edge of every
                user-item one. Defaults to True.

        Returns:
            Tensor: The edges, of shape (2, E), on the model's device.
        """
        if edges is None:
            edges = self._interactions.sparse.nonzero()
        users = torch.as_tensor(edges[0], dtype=torch.int64, device=self._device)
        items = torch.as_tensor(edges[1], dtype=torch.int64, device=self._device) + self._num_users
        if symmetric:
            return torch.stack([torch.cat([users, items]), torch.cat([items, users])])
        return torch.stack([users, items])

    def get_adj_mat(
        self,
        normalize: bool = False,
        edges: Optional[Tuple[Any, Any]] = None,
        symmetric: bool = True
    ) -> SparseAdjacency:
        """Get user-item edges as a sparse adjacency over the nodes of users and
        items (users first, then items), by default every training interaction
        in both directions.

        Args:
            normalize (bool): Whether to apply symmetric normalization
                (D^-0.5 * A * D^-0.5) to the adjacency.
            edges (Optional[Tuple[Any, Any]]): The user and item indices of the
                edges, as in `get_edge_index` (e.g. a dropped-out or per-rating
                subset of the interactions). Defaults to None, every training
                interaction.
            symmetric (bool): Whether to add the item-user edge of every
                user-item one. Defaults to True.

        Returns:
            SparseAdjacency: The sparse adjacency matrix.
        """
        edge_index = self.get_edge_index(edges, symmetric)
        size = self._num_items + self._num_users
        adj = SparseAdjacency(row=edge_index[0], col=edge_index[1], size=(size, size))

        if normalize:
            adj = self._symmetric_normalization(adj)

        return adj

    @staticmethod
    def _symmetric_normalization(adj: SparseAdjacency) -> SparseAdjacency:
        """Applies symmetric normalization: D_row^-0.5 * A * D_col^-0.5, with the
        degrees of rows and columns (the same for a symmetric adjacency).

        Args:
            adj (SparseAdjacency): The adjacency to normalize.

        Returns:
            SparseAdjacency: The normalized adjacency.
        """
        def inv_sqrt(deg: Tensor) -> Tensor:
            out = deg.pow(-0.5)
            return out.masked_fill_(torch.isinf(out), 0.0)

        row, col, _ = adj.coo()
        norm_vals = inv_sqrt(adj.sum(dim=1))[row] * inv_sqrt(adj.sum(dim=0))[col]

        return adj.set_value(norm_vals)

    def get_ego_embeddings(
        self, user_embedding: nn.Embedding, item_embedding: nn.Embedding
    ) -> Tensor:
        """Get the initial embedding of users and items and combine to an embedding matrix.

        Args:
            user_embedding (nn.Embedding): The user embeddings.
            item_embedding (nn.Embedding): The item embeddings.

        Returns:
            Tensor: Combined user and item embeddings.
        """
        user_embeddings = user_embedding.weight
        item_embeddings = item_embedding.weight
        ego_embeddings = torch.cat([user_embeddings, item_embeddings], dim=0)
        return ego_embeddings


class KnowledgeAwareMixin(ABC):
    """Mixin of recommenders, numpy or torch, consuming the knowledge graph of the
    first of their `loaders`, given either as `(head, relation, tail)` triples or
    already flattened into item features.

    With the triples, it exposes the KG's entity/relation counts, the item -> KG
    entity bridge (`item_entity_ids`), and the raw triples as parallel `int64`
    tensors (on the model's device, on CPU for numpy models) - the common ground any
    KG-aware model builds on, regardless of how it actually consumes the KG
    (translational embeddings, graph propagation, ...). With either,
    `get_item_kg_features` gives the knowledge of each item as features.
    """

    def __init__(
        self,
        model_config: RecommenderConfig,
        seed: int,
        interactions: Interactions,
        side_info: FoldSideInfo,
        *args,
        **kwargs
    ):
        super().__init__(model_config, seed, interactions, side_info, *args, **kwargs)

        # The device of the KG tensors: the model's, CPU for numpy models
        self._kg_device = getattr(self, "_device", torch.device("cpu"))
        self._kg = self._side_info.get(self.loaders[0])
        if "kg_triples" not in self._kg:
            return

        payload = self._kg["kg_triples"]

        self.n_entities = payload.n_entities
        self.n_relations = payload.n_relations

        self.item_entity_ids = payload.to_item_entity_tensor(device=self._kg_device)

        self.kg_heads = torch.as_tensor(payload.heads, dtype=torch.long, device=self._kg_device)
        self.kg_relations = torch.as_tensor(payload.relations, dtype=torch.long, device=self._kg_device)
        self.kg_tails = torch.as_tensor(payload.tails, dtype=torch.long, device=self._kg_device)

    def get_item_kg_features(self) -> sp.csr_matrix:
        """The knowledge of each item as binary features: the `item_features`
        payload or, from the triples, the `(relation, tail)` pairs of the item's
        entity, one feature per distinct pair.

        Returns:
            sp.csr_matrix: The `(num_items, n_features)` features.
        """
        if "item_features" in self._kg:
            return self._kg["item_features"].to_sparse()

        # The item of each entity, -1 for the entities that are not items
        entity_items = torch.full((self.n_entities,), -1, dtype=torch.long, device=self._kg_device)
        entity_items[self.item_entity_ids] = torch.arange(self._num_items, device=self._kg_device)

        items = entity_items[self.kg_heads]
        keep = items >= 0
        pairs = self.kg_relations[keep] * self.n_entities + self.kg_tails[keep]
        features, columns = torch.unique(pairs, return_inverse=True)

        features = sp.csr_matrix(
            (np.ones(len(columns), dtype=np.float32), (items[keep].cpu().numpy(), columns.cpu().numpy())),
            shape=(self._num_items, len(features))
        )
        return (features > 0).astype(np.float32)

    def build_interact_mat(self) -> torch.Tensor:
        """Build the row-normalized (D^{-1}A) user -> entity interaction matrix,
        i.e. the (n_users x n_entities) block of the full user/entity adjacency,
        remapping `self._interactions.sparse_tensor`'s item columns to their KG
        entity ids (row-normalization only ever mixes a user row with its own,
        entity-only, non-zero columns, so it is equivalent to normalize this block
        directly).

        Returns:
            torch.Tensor: The sparse (n_users x n_entities) interaction matrix.
        """
        row, col = self._interactions.sparse_tensor.indices()
        row, col = row.to(self._kg_device), col.to(self._kg_device)
        col = self.item_entity_ids[col]

        # D^{-1}, using the same per-user degree as the un-remapped matrix
        deg = torch.zeros(self._num_users, device=self._kg_device)
        deg.index_add_(0, row, torch.ones_like(row, dtype=torch.float32))
        d_inv = deg.pow(-1.)
        d_inv[torch.isinf(d_inv)] = 0.

        indices = torch.stack([row, col])
        values = d_inv[row]

        return torch.sparse_coo_tensor(
            indices, values, size=(self._num_users, self.n_entities), device=self._kg_device
        ).coalesce()
