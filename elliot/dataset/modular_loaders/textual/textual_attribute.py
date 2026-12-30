from typing import Any, Dict

from elliot.dataset.modular_loaders.abstract_loader import AbstractLoader
from elliot.dataset.modular_loaders.build import npy_matrix_to_embedding_payload, public_id_map
from elliot.dataset.modular_loaders.formats import EmbeddingPayload
from elliot.utils.enums import AlignmentMode, EntityAxis, Materialization
from elliot.utils.registry import side_info_registry


@side_info_registry.register(
    provides="item_features",
    format="embedding",
    alignment=AlignmentMode.PAD,
    materialization=Materialization.LAZY,
    entity_axis={"item_features": EntityAxis.ITEM}
)
class TextualAttribute(AbstractLoader):
    """One precomputed dense feature vector per item, from a `.npy` matrix with one
    row per item, named by the ids file beside it (see `elliot.utils.npy_ids_path`).
    Generic over what the vector represents - text/document embeddings, aspect-based
    sentiment embeddings, or any other precomputed per-item dense representation.
    """

    textual_features: str

    def __init__(self, **params: Any):
        super().__init__(**params)

        # The matrix, memory-mapped, and the row of each item in it
        self._matrix, self._rows = self.reader.read_npy(self.textual_features, mmap_mode="r", ids=True)

        # Narrow the item domain to the items with a row
        self.items = self.items & set(self._rows)

    def load(self) -> Dict[str, EmbeddingPayload]:
        """Build the `item_features` payload from the matrix, via the shared
        `npy_matrix_to_embedding_payload` adapter (honors `self.materialization` there,
        not here).

        Returns:
            Dict[str, EmbeddingPayload]: The `item_features` payload.
        """
        # Re-index to the current (post-filter) item domain
        id_map = public_id_map(self.items)

        payload = npy_matrix_to_embedding_payload(
            self._matrix, self._rows, id_map, self.materialization
        )
        return {"item_features": payload}
