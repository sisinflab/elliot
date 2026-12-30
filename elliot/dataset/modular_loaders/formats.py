"""Canonical interchange formats for side-information payloads: every modular loader
converts whatever raw format it reads into one of `EmbeddingPayload`, `TextPayload`,
or `GraphPayload` before handing it to a recommender (see `.build` for that half of the
pipeline). Each payload then knows how to:

- turn itself into the dense array/sparse matrix/tensor shape a recommender wants to
  compute with (the `to_*` methods);
- rebuild itself, from the public (shared/global) ids a loader's `discover()`/`filter()`
  narrowed to, into a fold's private-id view `0..n-1` (`remap`, and
  `EmbeddingPayload.remap_pairs` for `(user, item)`-pair-keyed data). Called only by
  `FoldSideInfo.get()`, it never mutates the shared payload in place.
"""

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class EmbeddingPayload:
    """Dense/sparse per-id numeric vectors, or a pairwise id x id matrix.

    Exactly one of `dense`, `sparse`, `row_loader` is expected to be populated:

    - `dense`/`sparse`: the whole matrix is already materialized in memory
      (`Materialization.MEMORY`).
    - `row_loader`: an on-demand accessor `row_index -> np.ndarray`, used instead of
      materializing the whole matrix when the loader declares `Materialization.LAZY`/
      `MMAP` (e.g. the rows of a memory-mapped `.npy` matrix, read on demand).

    `row_ids` lists the domain identifiers (item/user/token ids) in row order; `id_map`
    maps a domain identifier to its row index. `col_ids` optionally names what each
    column represents (a feature id, or the paired entity for an id x id matrix).

    Attributes:
        dense (np.ndarray, optional): Fully materialized dense matrix. Defaults to None.
        sparse (sp.spmatrix, optional): Fully materialized sparse matrix. Defaults to None.
        row_loader (Callable[[int], np.ndarray], optional): On-demand accessor
            `row_index -> np.ndarray`. Defaults to None.
        row_ids (List[Any], optional): The domain ids (item/user/token ids), in row
            order. Defaults to None.
        id_map (Dict[Any, int], optional): Mapping from a domain id to its row index.
            Defaults to None.
        col_ids (List[Any], optional): What each column represents (a feature id, or
            the paired entity for an id x id matrix). Defaults to None.
        shape (Tuple[int, int], optional): Shape of the payload. Defaults to None.
    """

    dense: Optional[np.ndarray] = None
    sparse: Optional[sp.spmatrix] = None
    row_loader: Optional[Callable[[int], np.ndarray]] = None
    row_ids: Optional[List[Any]] = None
    id_map: Optional[Dict[Any, int]] = None
    col_ids: Optional[List[Any]] = None
    shape: Optional[Tuple[int, int]] = None

    def to_dense(self, ids: Optional[Iterable[Any]] = None) -> np.ndarray:
        """Materialize the payload as a dense numpy matrix.

        If `ids` is given, only those rows are returned, in the given order (looked up via
        `id_map`); otherwise every row is returned in on-disk/matrix order.

        Args:
            ids (Iterable[Any], optional): Domain ids selecting (and ordering) the rows
                to return. Defaults to None, returning every row in on-disk/matrix order.

        Returns:
            np.ndarray: The dense matrix.

        Raises:
            ValueError: If the payload has no `dense`/`sparse`/`row_loader` data to materialize.
        """
        # row_loader-backed: read each requested row on demand
        if self.row_loader is not None:
            row_ids = list(ids) if ids is not None else list(self.row_ids or [])
            rows = [self.id_map[i] if self.id_map else i for i in row_ids]
            return self.read_rows(rows) if rows else np.empty((0, 0))

        # Already dense, or densify a sparse payload
        if self.dense is not None:
            dense = self.dense
        elif self.sparse is not None:
            dense = np.asarray(self.sparse.todense())
        else:
            raise ValueError("EmbeddingPayload has no dense/sparse/row_loader data to materialize.")

        # No id filtering requested: return every row as-is
        if ids is None or self.id_map is None:
            return dense
        idx = [self.id_map[i] for i in ids]
        return dense[idx]

    def read_rows(self, rows: Iterable[int]) -> np.ndarray:
        """Read some rows of a `row_loader`-backed payload into one array, copying each
        row into it as soon as it is read, so that no more than one row is held besides
        the array (e.g. a view of a memory-mapped matrix, `Materialization.MMAP`).

        Args:
            rows (Iterable[int]): Row indices, at least one.

        Returns:
            np.ndarray: The rows, in the given order, shape `(len(rows), *row_shape)`.
        """
        rows = list(rows)
        first = self.row_loader(rows[0])
        out = np.empty((len(rows), *np.shape(first)), dtype=np.asarray(first).dtype)
        out[0] = first
        del first
        for position, row in enumerate(rows[1:], start=1):
            out[position] = self.row_loader(row)
        return out

    def to_sparse(self) -> sp.csr_matrix:
        """Materialize the payload as a `scipy.sparse.csr_matrix`.

        Returns:
            sp.csr_matrix: The sparse matrix.

        Raises:
            ValueError: If the payload has no `dense`/`sparse` data to convert (i.e. it
                is `row_loader`-backed).
        """
        if self.sparse is not None:
            return self.sparse.tocsr()
        if self.dense is not None:
            return sp.csr_matrix(self.dense)
        raise ValueError(
            "EmbeddingPayload has no dense/sparse data to convert (it's row_loader-backed; "
            "use to_dense(ids=...) instead)."
        )

    def to_tensor(self, ids: Optional[Iterable[Any]] = None, device: Optional[Any] = None) -> torch.Tensor:
        """Materialize the payload as a dense `torch.Tensor`.

        Args:
            ids (Iterable[Any], optional): Domain ids selecting (and ordering) the rows
                to return. Defaults to None, returning every row in on-disk/matrix order.
            device (Any, optional): Device to move the resulting tensor to. Defaults to
                None, keeping the tensor on its default device.

        Returns:
            torch.Tensor: The dense tensor.
        """
        tensor = torch.as_tensor(self.to_dense(ids=ids), dtype=torch.float32)
        return tensor.to(device) if device is not None else tensor

    def remap(self, inv_mapping: List[Any]) -> "EmbeddingPayload":
        """Rebuild the (public-id-keyed) payload into a new `EmbeddingPayload` indexed by
        private ids `0..len(inv_mapping)-1`, where `inv_mapping[private_id]` is that
        private id's public counterpart.

        A `row_loader`-backed (LAZY/MMAP) payload is only wrapped - the private row is
        translated to the original public one and handed to the *same* underlying
        `row_loader`, so no heavy data is duplicated. A `dense`/`sparse` (MEMORY) payload
        is gathered into a fresh, fold-sized copy: the one unavoidable cost of handing
        back something indexable by private id with zero further lookups.

        A square pairwise payload (item-item/user-user similarity, where `col_ids` is the
        same domain as `row_ids` - see `pairwise_raw_to_embedding_payload`) has both axes
        remapped together; any other `col_ids` (a feature/vocabulary axis, not a user/item
        id) is left untouched.

        Args:
            inv_mapping (List[Any]): Inverse (user or item) mapping from private indices
                back to public ids; `inv_mapping[private_id]` is that private id's public
                counterpart.

        Returns:
            EmbeddingPayload: The payload, remapped into this fold's private-id view.

        Raises:
            ValueError: If the payload has no `id_map` to remap against.
            KeyError: If any id in `inv_mapping` is missing from `id_map`: that would
                mean this fold's users/items aren't actually covered by the loader's
                domain, which `discover()`/`filter()`'s cross-loader intersection is
                supposed to already guarantee - surfacing it loudly here is cheaper than
                a silent user/item misalignment downstream.
        """
        if self.id_map is None:
            raise ValueError("Cannot remap an EmbeddingPayload with no id_map.")

        missing = [k for k in inv_mapping if k not in self.id_map]
        if missing:
            raise KeyError(
                f"{len(missing)} id(s) from this fold are not covered by the loader's "
                f"payload domain (e.g. {missing[:5]}) - discover()/filter() should "
                f"already guarantee every fold's users/items are covered; this signals a "
                f"domain-intersection bug."
            )

        public_rows = [self.id_map[pub] for pub in inv_mapping]
        n = len(inv_mapping)
        private_row_ids = list(range(n))
        private_id_map = dict(zip(private_row_ids, private_row_ids))

        # A square pairwise payload gets both axes remapped together
        square = self.col_ids is not None and list(self.col_ids) == list(self.row_ids or [])
        private_col_ids = private_row_ids if square else self.col_ids

        # LAZY/MMAP: wrap the existing row_loader, translating private -> public row
        if self.row_loader is not None:
            original_loader = self.row_loader

            def wrapped_row_loader(private_row, _rows=public_rows, _loader=original_loader):
                return _loader(_rows[private_row])

            shape = (n,) + tuple(self.shape[1:]) if self.shape else None
            return EmbeddingPayload(
                row_loader=wrapped_row_loader,
                row_ids=private_row_ids,
                id_map=private_id_map,
                col_ids=private_col_ids,
                shape=shape,
            )

        # MEMORY (dense): gather the fold's rows into a fresh, fold-sized copy
        if self.dense is not None:
            dense = self.dense[public_rows]
            if square:
                dense = dense[:, public_rows]
            return EmbeddingPayload(
                dense=dense,
                row_ids=private_row_ids,
                id_map=private_id_map,
                col_ids=private_col_ids,
                shape=dense.shape
            )

        # MEMORY (sparse): same gather, on the sparse matrix
        if self.sparse is not None:
            sparse = self.sparse.tocsr()[public_rows]
            if square:
                sparse = sparse.tocsc()[:, public_rows].tocsr()
            return EmbeddingPayload(
                sparse=sparse,
                row_ids=private_row_ids,
                id_map=private_id_map,
                col_ids=private_col_ids,
                shape=sparse.shape
            )

        raise ValueError("EmbeddingPayload has no dense/sparse/row_loader data to remap.")

    def remap_pairs(self, u_map: Dict[Any, int], i_map: Dict[Any, int]) -> "EmbeddingPayload":
        """Re-key a `(user, item)`-pair-identified payload from public `(user, item)` 
        pairs to this fold's private ones.

        Unlike `remap`, this never raises on a missing id and never reindexes `0..n-1`:
        not every private `(user, item)` pair is expected to have a row (this data is
        inherently sparse, one row per *interaction* rather than per entity), so a pair
        whose user or item falls outside this fold is simply dropped. The underlying
        `dense`/`sparse`/`row_loader` is reused as-is (only the `id_map` keys change),
        since row positions themselves are untouched.

        Args:
            u_map (Dict[Any, int]): User mapping from public ids to private indices.
            i_map (Dict[Any, int]): Item mapping from public ids to private indices.

        Returns:
            EmbeddingPayload: The payload, re-keyed to this fold's private `(user, item)`
                pairs.

        Raises:
            ValueError: If the payload has no `id_map` to remap against.
        """
        if self.id_map is None:
            raise ValueError("Cannot remap an EmbeddingPayload with no id_map.")

        # Re-key each (user, item) pair to private ids, dropping pairs outside this fold
        private_id_map = {
            (u_map[u], i_map[i]): row
            for (u, i), row in self.id_map.items()
            if u in u_map and i in i_map
        }

        return EmbeddingPayload(
            dense=self.dense,
            sparse=self.sparse,
            row_loader=self.row_loader,
            row_ids=list(private_id_map.keys()),
            id_map=private_id_map,
            col_ids=self.col_ids,
            shape=self.shape,
        )


@dataclass
class TextPayload:
    """Raw text and/or tokenized sequences per id.

    Attributes:
        tokens (Dict[Any, List[int]], optional): Tokenized sequence per id.
            Defaults to None.
        raw_text (Dict[Any, str], optional): Raw text per id. Defaults to None.
        id_map (Dict[Any, int], optional): Mapping from a domain id to its row index.
            Defaults to None.
        vocab_size (int, optional): Size of the shared vocabulary the tokens are
            drawn from. Defaults to None.
    """

    tokens: Optional[Dict[Any, List[int]]] = None
    raw_text: Optional[Dict[Any, str]] = None
    id_map: Optional[Dict[Any, int]] = None
    vocab_size: Optional[int] = None

    def to_padded_ids(self, max_len: int, pad_value: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Pad/truncate `tokens` (`dict[id -> list[int]]`) to a fixed-length
        `(n_ids, max_len)` int array, plus the (pre-padding) sequence lengths, both ordered
        according to `id_map` (falling back to `tokens`' own order).

        Args:
            max_len (int): Fixed sequence length to pad/truncate every row to.
            pad_value (int): Value used to fill padding positions. Defaults to 0.

        Returns:
            Tuple[np.ndarray, np.ndarray]: The `(n_ids, max_len)` padded token array and
                the (pre-padding) sequence lengths.
        """
        tokens = self.tokens or {}
        ids = list(self.id_map.keys()) if self.id_map else list(tokens.keys())
        padded = np.full((len(ids), max_len), pad_value, dtype=np.int64)
        lengths = np.zeros(len(ids), dtype=np.int64)

        # Truncate each id's token sequence to max_len and copy it into its padded row
        for row, entity_id in enumerate(ids):
            seq = tokens.get(entity_id, [])
            length = min(len(seq), max_len)
            padded[row, :length] = seq[:length]
            lengths[row] = length

        return padded, lengths

    def remap(self, inv_mapping: List[Any]) -> "TextPayload":
        """`TextPayload` counterpart of `EmbeddingPayload.remap`, same private-id
        contract (including the loud `KeyError` on an uncovered fold id) - there's no
        row_loader-style variant to preserve since `TextPayload` is always plain dicts.

        Args:
            inv_mapping (List[Any]): Inverse (user or item) mapping from private indices
                back to public ids; `inv_mapping[private_id]` is that private id's public
                counterpart.

        Returns:
            TextPayload: The payload, remapped into this fold's private-id view.

        Raises:
            ValueError: If the payload has no `id_map` to remap against.
            KeyError: If any id in `inv_mapping` is missing from `id_map`.
        """
        if self.id_map is None:
            raise ValueError("Cannot remap a TextPayload with no id_map.")

        missing = [k for k in inv_mapping if k not in self.id_map]
        if missing:
            raise KeyError(
                f"{len(missing)} id(s) from this fold are not covered by the loader's "
                f"payload domain (e.g. {missing[:5]})."
            )

        # Re-key both the tokens and raw-text dicts from public to private ids
        tokens = (
            {i: self.tokens.get(pub, []) for i, pub in enumerate(inv_mapping)}
            if self.tokens is not None else None
        )
        raw_text = (
            {i: self.raw_text.get(pub) for i, pub in enumerate(inv_mapping)}
            if self.raw_text is not None else None
        )
        private_id_map = {i: i for i in range(len(inv_mapping))}

        return TextPayload(
            tokens=tokens,
            raw_text=raw_text,
            id_map=private_id_map,
            vocab_size=self.vocab_size
        )


@dataclass
class GraphPayload:
    """Canonical RDF-triple encoding: parallel (head, relation, tail) id arrays.

    Attributes:
        heads (np.ndarray): Head entity id per triple.
        relations (np.ndarray): Relation id per triple.
        tails (np.ndarray): Tail entity id per triple.
        id2entity (Dict[int, Any], optional): Final id -> raw KG entity id index (see
            `build_entity_relation_index`) - always keyed by the final id,
            so a model that supports explainability can always report a final id
            back to the real-world entity it corresponds to. Defaults to None.
        id2relation (Dict[int, Any], optional): Final id -> raw KG relation id index,
            analogous to `id2entity`. Defaults to None.
        n_entities (int): Number of entities in the graph. Defaults to 0.
        n_relations (int): Number of relations in the graph. Defaults to 0.
        item_entity_map (Dict[Any, int]): Item id -> KG entity id map, always
            populated (a KG-propagation model needs every item it embeds to have a
            counterpart) - empty only when `item_mapping` was misconfigured to
            resolve to nothing.
    """

    heads: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    relations: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    tails: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    id2entity: Optional[Dict[int, Any]] = None
    id2relation: Optional[Dict[int, Any]] = None
    n_entities: int = 0
    n_relations: int = 0
    item_entity_map: Dict[Any, int] = field(default_factory=dict)

    def to_edge_index(self) -> torch.Tensor:
        """Return a `(2, n_edges)` `torch.LongTensor` edge index, treating each
        (head, tail) pair as an edge (relations are dropped here - use `to_typed_edge_index` for relation-aware
        propagation).

        Returns:
            torch.Tensor: The `(2, n_edges)` edge index.
        """
        heads = torch.as_tensor(self.heads, dtype=torch.long)
        tails = torch.as_tensor(self.tails, dtype=torch.long)
        return torch.stack([heads, tails], dim=0)

    def to_typed_edge_index(self, device: Optional[Any] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Relation-aware counterpart of `to_edge_index`: a `(2, n_edges)` edge index
        plus its parallel `(n_edges,)` relation type, with one edge per distinct
        (head, relation, tail) triple rather than per occurrence in the raw data, as a
        relation-aware KG-propagation model (e.g. KGIN) expects. Two edges are only
        duplicates if they also share the same relation.

        Args:
            device (Any, optional): Device to move the results to. Defaults to None,
                keeping them on their default device.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The de-duplicated `(2, n_edges)` edge
                index and the matching `(n_edges,)` relation types.
        """
        triples = torch.as_tensor(np.stack([self.heads, self.tails, self.relations], axis=1), dtype=torch.long)
        unique_triples = torch.unique(triples, dim=0)

        edge_index = unique_triples[:, :2].T.contiguous()
        edge_type = unique_triples[:, 2].contiguous()
        if device is not None:
            edge_index, edge_type = edge_index.to(device), edge_type.to(device)
        return edge_index, edge_type

    def to_adjacency(self, n_nodes: int) -> sp.csr_matrix:
        """Build a `(n_nodes, n_nodes)` sparse adjacency matrix (unweighted, one entry
        per (head, tail) edge, symmetrized).

        Args:
            n_nodes (int): Total number of nodes, i.e. the matrix's side length.

        Returns:
            sp.csr_matrix: The `(n_nodes, n_nodes)` sparse adjacency matrix.
        """
        heads, tails = self.heads, self.tails

        # Symmetrize: add both (head, tail) and (tail, head) edges
        rows = (
            np.concatenate([heads, tails])
            if len(heads) else np.empty(0, dtype=np.int64)
        )
        cols = (
            np.concatenate([tails, heads])
            if len(tails) else np.empty(0, dtype=np.int64)
        )
        data = np.ones(len(rows), dtype=np.float32)

        return sp.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))

    def to_item_entity_tensor(self, device: Optional[Any] = None) -> torch.Tensor:
        """Materialize `item_entity_map` into a dense `int64` `torch.LongTensor` indexed
        by private item id `0..n_items-1` - the bridge a recommender needs to gather its
        own (private-index-ordered) item embeddings from the KG's shared entity
        embedding table.

        The payload is expected to already be this fold's private-id view (as returned
        by `FoldSideInfo.get()`, via `remap`), i.e. `item_entity_map` keyed by private
        item id, not the loader's raw public-id-keyed one.

        Args:
            device (Any, optional): Device to move the resulting tensor to. Defaults to
                None, keeping the tensor on its default device.

        Returns:
            torch.Tensor: The `int64` entity id tensor, indexed by private item id.
        """
        n_items = len(self.item_entity_map)
        tensor = torch.tensor(
            [self.item_entity_map[i] for i in range(n_items)], dtype=torch.long
        )
        return tensor.to(device) if device is not None else tensor

    def remap(self, inv_mapping: List[Any]) -> "GraphPayload":
        """`GraphPayload` counterpart of `TextPayload.remap`: only `item_entity_map`
        (item id -> KG entity id) is user/item-keyed, so only it is re-keyed from public
        to private item ids `0..len(inv_mapping)-1`. Every other field (`heads`/
        `relations`/`tails`, `id2entity`/`id2relation`) lives in the KG's own
        entity/relation id space - shared across the whole dataset rather than scoped to
        one fold - so it is passed through unchanged.

        Args:
            inv_mapping (List[Any]): Inverse item mapping from private indices back to
                public ids; `inv_mapping[private_id]` is that private id's public
                counterpart.

        Returns:
            GraphPayload: The payload, with `item_entity_map` remapped into this fold's
                private-id view.

        Raises:
            KeyError: If any id in `inv_mapping` is missing from `item_entity_map`:
                that would mean this fold's items aren't actually covered by the
                loader's domain, which `discover()`/`filter()`'s cross-loader
                intersection is supposed to already guarantee - surfacing it loudly here
                is cheaper than a silent item misalignment downstream.
        """
        missing = [pub for pub in inv_mapping if pub not in self.item_entity_map]
        if missing:
            raise KeyError(
                f"{len(missing)} id(s) from this fold are not covered by the loader's "
                f"payload domain (e.g. {missing[:5]}) - discover()/filter() should "
                f"already guarantee every fold's items are covered; this signals a "
                f"domain-intersection bug."
            )

        item_entity_map = {i: self.item_entity_map[pub] for i, pub in enumerate(inv_mapping)}

        return GraphPayload(
            heads=self.heads,
            relations=self.relations,
            tails=self.tails,
            id2entity=self.id2entity,
            id2relation=self.id2relation,
            n_entities=self.n_entities,
            n_relations=self.n_relations,
            item_entity_map=item_entity_map
        )


Payload = Union[EmbeddingPayload, TextPayload, GraphPayload]
