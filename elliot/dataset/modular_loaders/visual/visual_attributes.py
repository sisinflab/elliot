from typing import Any, Dict, Optional, Tuple
import numpy as np

from elliot.dataset.modular_loaders.abstract_loader import AbstractLoader
from elliot.dataset.modular_loaders.build import npy_matrix_to_embedding_payload, public_id_map
from elliot.dataset.modular_loaders.formats import EmbeddingPayload
from elliot.utils.enums import AlignmentMode, EntityAxis, Materialization
from elliot.utils.registry import side_info_registry


@side_info_registry.register(
    provides="item_features",
    format="embedding",
    alignment=AlignmentMode.PAD,
    materialization=Materialization.MMAP,
    entity_axis={
        "visual_features": EntityAxis.ITEM,
        "visual_pca_features": EntityAxis.ITEM,
        "visual_feat_map_features": EntityAxis.ITEM,
    }
)
class VisualAttributes(AbstractLoader):
    """One or more precomputed dense feature vectors per item - raw, PCA-reduced,
    and/or feature-map - each a `.npy` matrix with one row per item, named by the ids
    file beside it (see `elliot.utils.npy_ids_path`: `<matrix>_ids.tsv`, line `k`
    naming the item of row `k`). Any combination of the three may be configured: only
    the configured ones are returned by `load()`, and only the items in all of them
    are kept.
    """

    visual_features: Optional[str] = None
    visual_pca_features: Optional[str] = None
    visual_feat_map_features: Optional[str] = None

    def __init__(self, **params: Any):
        super().__init__(**params)

        # Every configured matrix, memory-mapped, and the row of each item in it, by payload name
        self._matrices: Dict[str, Tuple[np.ndarray, Dict[str, int]]] = {}
        for name in ("visual_features", "visual_pca_features", "visual_feat_map_features"):
            path = getattr(self, name)
            if path:
                self._matrices[name] = self.reader.read_npy(path, mmap_mode="r", ids=True)

        # Narrow the item domain to the items with every configured feature
        for _, rows in self._matrices.values():
            self.items = self.items & set(rows)

    def load(self) -> Dict[str, EmbeddingPayload]:
        """Build one `EmbeddingPayload` per configured matrix, via the shared
        `npy_matrix_to_embedding_payload` adapter. With `MMAP` (the registered default)
        or `LAZY` each payload exposes a `row_loader`, so a consumer like VBPR reads
        only the rows it needs from the memory-mapped matrix; with `MEMORY` each payload
        is a dense matrix instead.

        Returns:
            Dict[str, EmbeddingPayload]: The configured `visual_features`/
                `visual_pca_features`/`visual_feat_map_features` payloads.
        """
        # Re-index to the current (post-filter) item domain
        id_map = public_id_map(self.items)

        return {
            name: npy_matrix_to_embedding_payload(matrix, rows, id_map, self.materialization)
            for name, (matrix, rows) in self._matrices.items()
        }
