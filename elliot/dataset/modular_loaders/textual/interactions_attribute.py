from typing import Any, Dict

from elliot.dataset.modular_loaders.abstract_loader import AbstractLoader
from elliot.dataset.modular_loaders.build import npy_matrix_to_embedding_payload
from elliot.dataset.modular_loaders.formats import EmbeddingPayload
from elliot.utils.enums import AlignmentMode, EntityAxis, Materialization
from elliot.utils.registry import side_info_registry


@side_info_registry.register(
    provides="interaction_features",
    format="embedding",
    alignment=AlignmentMode.PAD,
    materialization=Materialization.LAZY,
    entity_axis={"interaction_features": EntityAxis.PAIR}
)
class InteractionsTextualAttributes(AbstractLoader):
    """One precomputed dense feature vector per *interaction* (e.g. a review-text
    embedding), from a `.npy` matrix with one row per interaction, named by the ids
    file beside it (see `elliot.utils.npy_ids_path`) with the per-interaction id
    that `interaction_ids` (user, item, interaction id) gives each `(user, item)` pair.
    Unlike `TextualAttribute`, this loader's row identity is the `(user, item)` pair.
    """

    interaction_ids: str
    interaction_features: str

    def __init__(self, **params: Any):
        super().__init__(**params)

        # The matrix, memory-mapped, and the row of each interaction id in it
        self._matrix, rows = self.reader.read_npy(self.interaction_features, mmap_mode="r", ids=True)

        # Keep only the interactions with a row
        interactions = self.reader.read_tabular(
            path=self.interaction_ids,
            header=self._reader_config.header,
            sep=self._reader_config.sep,
            encoding=self._reader_config.encoding,
            pandas_kwargs={"dtype": str}
        )
        interactions = interactions[interactions[2].isin(rows.keys())]
        self._rows = {
            (user, item): rows[key]
            for user, item, key in zip(interactions[0], interactions[1], interactions[2])
        }

        # Narrow the user/item domain to those actually referenced in an interaction
        self.users = self.users & set(interactions[0].unique().tolist())
        self.items = self.items & set(interactions[1].unique().tolist())

    def load(self) -> Dict[str, EmbeddingPayload]:
        """Build the per-interaction `EmbeddingPayload` via the shared
        `npy_matrix_to_embedding_payload` adapter (honors `self.materialization` there,
        not here).

        Returns:
            Dict[str, EmbeddingPayload]: The `interaction_features` payload.
        """
        # Keep only interactions whose user and item are both in the current domain
        pairs = sorted(
            (user, item) for user, item in self._rows
            if user in self.users and item in self.items
        )
        id_map = {pair: idx for idx, pair in enumerate(pairs)}

        payload = npy_matrix_to_embedding_payload(
            self._matrix, self._rows, id_map, self.materialization
        )
        return {"interaction_features": payload}
