from typing import Any, Dict

from elliot.dataset.modular_loaders.abstract_loader import AbstractLoader
from elliot.dataset.modular_loaders.build import (
    pairwise_ids_from_raw,
    pairwise_raw_to_embedding_payload,
    public_id_map
)
from elliot.dataset.modular_loaders.formats import EmbeddingPayload
from elliot.utils.enums import EntityAxis
from elliot.utils.registry import side_info_registry


@side_info_registry.register(
    provides="item_features",
    format="embedding",
    entity_axis={"item_similarity": EntityAxis.ITEM}
)
class ItemItem(AbstractLoader):
    """Square item-item similarity/sentiment matrix, read from a pairwise JSON file
    (see `pairwise_raw_to_embedding_payload` for the supported raw layouts).
    """

    interactions_ii: str

    def __init__(self, **params: Any):
        super().__init__(**params)

        # Initializing variables
        self._raw: Dict[str, Any] = {}

        self._raw = self.reader.read_json(
            path=self.interactions_ii,
            encoding=self._reader_config.encoding
        )

        # Narrow the item domain to ids actually referenced in the similarity file
        self.items = self.items & pairwise_ids_from_raw(self._raw)

    def load(self) -> Dict[str, EmbeddingPayload]:
        """Build the `item_similarity` payload from `self._raw`.

        Returns:
            Dict[str, EmbeddingPayload]: The `item_similarity` payload.
        """
        id_map = public_id_map(self.items)
        payload = pairwise_raw_to_embedding_payload(self._raw, id_map)
        return {"item_similarity": payload}
