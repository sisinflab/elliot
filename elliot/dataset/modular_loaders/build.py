"""Raw data -> canonical payload: turns already-read raw data (a `.npy` matrix, a
parsed JSON dict, a list of KG triples, ...) into one of the canonical payloads (see
`elliot.dataset.modular_loaders.formats`). Every function here is a pure, in-memory
transform; reading the raw file itself is `elliot.utils.read.Reader`'s job.
"""

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import numpy as np
import scipy.sparse as sp

from elliot.dataset.modular_loaders.formats import EmbeddingPayload, GraphPayload
from elliot.utils.enums import Materialization


def id_sort_key(entity_id: Any) -> Tuple[int, Any]:
    """Natural sort key for a string id: numeric ids (`"2"`, `"10"`) sort by their
    integer value and before every non-numeric id, which sort lexicographically - so
    `"2" < "10"`, as a numeric KG dump expects. Only orders ids: their identity is
    always the plain string (see `AbstractLoader`).

    Args:
        entity_id (Any): The id to sort.

    Returns:
        Tuple[int, Any]: The sort key.
    """
    s = str(entity_id)
    return (0, int(s)) if s.isdigit() else (1, s)


def public_id_map(ids: Iterable[Any], priority: Optional[Iterable[Any]] = None) -> Dict[Any, int]:
    """Assign a deterministic `0..n-1` row index to every id in `ids`. With no
    `priority`, ids are indexed in natural sorted order (see `id_sort_key`). With
    `priority`, the ids in it (deduped, order preserved, anything not in `ids`
    dropped) get the lowest indices first, in that order; every other id follows, in
    natural sorted order - e.g. so an item's KG entity always gets a lower id than
    any other KG entity.

    Args:
        ids (Iterable[Any]): The domain ids to index.
        priority (Iterable[Any], optional): Ids to place first, in this order.
            Defaults to None, indexing every id in natural sorted order.

    Returns:
        Dict[Any, int]: Mapping from a domain id to its row index.
    """
    ids = set(ids)
    if not priority:
        return {entity_id: idx for idx, entity_id in enumerate(sorted(ids, key=id_sort_key))}

    priority_ids = list(dict.fromkeys(i for i in priority if i in ids))
    remaining_ids = sorted(ids - set(priority_ids), key=id_sort_key)

    id_map = {entity_id: idx for idx, entity_id in enumerate(priority_ids)}
    id_map.update({entity_id: idx + len(priority_ids) for idx, entity_id in enumerate(remaining_ids)})
    return id_map


def npy_matrix_to_embedding_payload(
    matrix: np.ndarray,
    rows: Dict[Any, int],
    id_map: Dict[Any, int],
    materialization: Materialization = Materialization.MMAP
) -> EmbeddingPayload:
    """Build an `EmbeddingPayload` from a matrix holding one row per id (as
    `Reader.read_npy(path, mmap_mode="r", ids=True)` gives it, with `rows`), keeping
    only the ids of `id_map`, in its order. `MEMORY` copies the rows of those ids into
    a dense matrix, `LAZY` and `MMAP` give a `row_loader` reading a row only when it is
    requested, `LAZY` as a fresh copy, `MMAP` as a view of `matrix` (for a
    memory-mapped one, a read-only view of the file, backed by the OS page cache
    across repeated accesses).

    Args:
        matrix (np.ndarray): The matrix, usually memory-mapped.
        rows (Dict[Any, int]): The row of the matrix holding each id.
        id_map (Dict[Any, int]): Mapping from a domain id to its row index in the
            payload; every id must be in `rows`.
        materialization (Materialization): Materialization strategy. Defaults to `MMAP`.

    Returns:
        EmbeddingPayload: The payload, materialized or on-demand per `materialization`.
    """
    # The matrix row of each payload row
    row_ids = sorted(id_map, key=id_map.get)
    source = np.array([rows[entity_id] for entity_id in row_ids], dtype=np.int64)
    shape = (len(row_ids), *matrix.shape[1:])

    # MEMORY: copy the rows of the domain, and only them, into memory
    if materialization == Materialization.MEMORY:
        dense = np.array(matrix[source])
        return EmbeddingPayload(dense=dense, row_ids=row_ids, id_map=dict(id_map), shape=shape)

    # LAZY/MMAP: read each row only when it is requested
    copy = materialization == Materialization.LAZY

    def row_loader(row_idx, _matrix=matrix, _source=source, _copy=copy):
        row = _matrix[_source[row_idx]]
        return np.array(row) if _copy else row

    return EmbeddingPayload(row_loader=row_loader, row_ids=row_ids, id_map=dict(id_map), shape=shape)


def feature_map_to_sparse(
    feature_map: Dict[Any, List[Any]],
    id_map: Dict[Any, int],
    n_cols: int,
) -> sp.csr_matrix:
    """Build a one-hot `(len(id_map), n_cols)` sparse matrix from a categorical
    multi-hot feature map (`dict[id -> list[feature id]]`) plus a row-id index.

    Args:
        feature_map (Dict[Any, List[Any]]): Mapping from an id to its list of
            (already contiguous) feature ids.
        id_map (Dict[Any, int]): Mapping from a domain id to its row index.
        n_cols (int): Number of columns (distinct feature ids) in the matrix.

    Returns:
        sp.csr_matrix: The one-hot sparse matrix.
    """
    rows, cols = [], []
    for entity_id, feature_ids in feature_map.items():
        # Skip ids outside id_map (e.g. filtered out of the domain)
        row = id_map.get(entity_id)
        if row is None:
            continue
        for f in feature_ids:
            rows.append(row)
            cols.append(f)

    # One-hot: every (row, feature) pair gets weight 1.0
    data = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(id_map), n_cols))


def raw_feature_map_to_embedding_payload(feature_map: Dict[Any, List[Any]], items: Iterable[Any]) -> EmbeddingPayload:
    """Build a categorical multi-hot `EmbeddingPayload` from a raw `dict[id -> list[feature
    id]]` whose feature ids are not yet a contiguous `0..n` column index (this function
    assigns that index itself) - the shape produced by `ItemAttributes`, `ChainedKG`
    and `KGPathFeatures` alike, whichever raw KG/attribute format each reads.

    Args:
        feature_map (Dict[Any, List[Any]]): Mapping from an id to its list of (not
            yet contiguous) feature ids.
        items (Iterable[Any]): The domain ids defining the payload's rows.

    Returns:
        EmbeddingPayload: The categorical multi-hot payload.
    """
    id_map = public_id_map(items)
    row_ids = sorted(id_map, key=id_map.get)

    # Assign a contiguous 0..n-1 column index to every distinct feature id
    features = sorted({f for i in row_ids for f in feature_map.get(i, [])})
    public_features = {f: idx for idx, f in enumerate(features)}

    # Translate each row's raw feature ids into the new contiguous column index
    translated_map = {i: [public_features[f] for f in feature_map.get(i, [])] for i in row_ids}
    sparse = feature_map_to_sparse(translated_map, id_map, len(features))

    return EmbeddingPayload(
        sparse=sparse,
        row_ids=row_ids,
        id_map=id_map,
        col_ids=features,
        shape=sparse.shape
    )


def pairwise_ids_from_raw(raw: Dict[str, Any]) -> Set[str]:
    """Collect the full id domain referenced by a pairwise JSON dict (item-item/
    user-user similarity or sentiment, already parsed via `Reader.read_json`), in
    either of the two raw layouts `pairwise_raw_to_embedding_payload` understands,
    *without* building the sparse matrix - just enough to let a loader know
    its own users/items domain ahead of the (potentially much larger) `load()` pass.

    Args:
        raw (Dict[str, Any]): Raw pairwise dict, already parsed via `Reader.read_json`,
            in either of the two supported layouts (see `pairwise_raw_to_embedding_payload`).

    Returns:
        Set[str]: The full id domain referenced by `raw`, every id as a string (see
            `AbstractLoader`).
    """
    ids: Set[Any] = set()
    for key, value in raw.items():
        # Adjacency-list entry: collect the source id and every target id
        if isinstance(value, list):
            ids.add(str(key))
            ids.update(str(v) for v in value)

        # Weighted-pair-key entry: split "a_b" into its two ids
        else:
            a_key, b_key = str(key).split("_", 1)
            ids.add(a_key)
            ids.add(b_key)

    return ids


def pairwise_raw_to_embedding_payload(raw: Dict[str, Any], id_map: Dict[str, int]) -> EmbeddingPayload:
    """Build a square pairwise `EmbeddingPayload` (item-item/user-user similarity or
    sentiment) from a dict already parsed (via `Reader.read_json`) from either of the
    two raw layouts used across the pairwise loaders - told apart per-entry by the
    value's type, so both can even coexist in the same file:

    - adjacency-list: `{"a": ["b", "c"]}` (unweighted, edge weight defaults to `1.0`)
    - weighted-pair-key: `{"a_b": 0.42}` (`_`-joined pair key, explicit float weight)

    Args:
        raw (Dict[str, Any]): Raw pairwise dict, already parsed via `Reader.read_json`,
            in either of the two supported layouts.
        id_map (Dict[str, int]): Mapping from a domain id to its row index.

    Returns:
        EmbeddingPayload: The square pairwise payload.
    """
    rows, cols, data = [], [], []
    for key, value in raw.items():
        # Adjacency-list entry: unweighted edges, weight defaults to 1.0
        if isinstance(value, list):
            src = str(key)
            if src not in id_map:
                continue
            for dst_key in value:
                dst = str(dst_key)
                if dst not in id_map:
                    continue
                rows.append(id_map[src])
                cols.append(id_map[dst])
                data.append(1.0)

        # Weighted-pair-key entry: explicit float weight
        else:
            a_key, b_key = str(key).split("_", 1)
            src, dst = a_key, b_key
            if src not in id_map or dst not in id_map:
                continue
            rows.append(id_map[src])
            cols.append(id_map[dst])
            data.append(float(value))

    row_ids = sorted(id_map, key=id_map.get)
    sparse = sp.csr_matrix((data, (rows, cols)), shape=(len(id_map), len(id_map)))
    return EmbeddingPayload(
        sparse=sparse,
        row_ids=row_ids,
        id_map=dict(id_map),
        col_ids=row_ids,
        shape=sparse.shape
    )


def build_entity_relation_index(
    triples: List[Tuple[str, str, str]],
    reciprocal: bool = False,
    priority_entities: Optional[Iterable[Any]] = None,
) -> Tuple[List[Tuple[str, str, str]], Dict[str, int], Dict[str, int]]:
    """From a list of `(s, p, o)` string triples, build sorted (deterministic)
    `entity2id`/`relation2id` indices. When `reciprocal`, an `inverse_<predicate>`
    relation plus the reversed `(o, inverse_p, s)` triple is added for every original
    triple.

    Args:
        triples (List[Tuple[str, str, str]]): The `(subject, predicate, object)`
            string triples.
        reciprocal (bool): If True, add an `inverse_<predicate>` relation plus the
            reversed triple for every original triple. Defaults to False.
        priority_entities (Iterable[Any], optional): Entities to assign the lowest
            ids first, in this order (see `public_id_map`) - e.g. an item's KG
            entity, so it lands before any other KG entity. Defaults to None,
            indexing every entity in plain sorted order.

    Returns:
        Tuple[List[Tuple[str, str, str]], Dict[str, int], Dict[str, int]]:
            `(triples, entity2id, relation2id)`, where `triples` includes the added
            reciprocal triples, if any.
    """
    # Add the reversed inverse-relation triple for every original one
    if reciprocal:
        triples = list(triples) + [(o, f"inverse_{p}", s) for (s, p, o) in triples]

    # Collect every distinct entity (as head or tail) and relation
    entities = {s for s, _, _ in triples} | {o for _, _, o in triples}
    predicates = {p for _, p, _ in triples}

    entity2id = public_id_map(entities, priority=priority_entities)
    relation2id = public_id_map(predicates)
    return triples, entity2id, relation2id


def triples_to_graph_payload(
    triples: List[Tuple[str, str, str]],
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    item_entity_map: Dict[Any, int],
    remap_entity: bool = True,
    remap_relation: bool = True
) -> GraphPayload:
    """Vectorize `(s, p, o)` string triples into the canonical `GraphPayload`, using an
    existing `entity2id`/`relation2id` index (see `build_entity_relation_index`).

    Args:
        triples (List[Tuple[str, str, str]]): The `(subject, predicate, object)`
            string triples.
        entity2id (Dict[str, int]): Existing entity id index (see
            `build_entity_relation_index`), keyed by whatever id `triples`
            themselves use - used here only to vectorize them.
        relation2id (Dict[str, int]): Existing relation id index, analogous to
            `entity2id`.
        item_entity_map (Dict[Any, int]): Item id -> KG entity id map, exposed on
            the produced payload as-is.
        remap_entity (bool): If True, vectorize the triples' subject/object strings 
            into the `entity2id` index. Defaults to True.
        remap_relation (bool): If True, vectorize the triples' predicate strings 
            into the `relation2id` index. Defaults to True.

    Returns:
        GraphPayload: The vectorized triples.
    """
    # Without remapping, the triples already hold the final ids, as numeric strings
    heads = [entity2id[s] if remap_entity else int(s) for s, _, _ in triples]
    relations = [relation2id[p] if remap_relation else int(p) for _, p, _ in triples]
    tails = [entity2id[o] if remap_entity else int(o) for _, _, o in triples]

    # Vectorize each triple's (head, relation, tail) into parallel int-id arrays
    heads = np.array(heads, dtype=np.int64)
    relations = np.array(relations, dtype=np.int64)
    tails = np.array(tails, dtype=np.int64)

    # Build final id -> raw KG entity id mapping only if raw KG entity ids are provided
    id2entity = (
        None if all(str(raw_id) == str(final_id) for raw_id, final_id in entity2id.items())
        else {int(final_id): raw_id for raw_id, final_id in entity2id.items()}
    )
    id2relation = (
        None if all(str(raw_id) == str(final_id) for raw_id, final_id in relation2id.items())
        else {int(final_id): raw_id for raw_id, final_id in relation2id.items()}
    )

    return GraphPayload(
        heads=heads,
        relations=relations,
        tails=tails,
        id2entity=id2entity,
        id2relation=id2relation,
        n_entities=len(entity2id),
        n_relations=len(relation2id),
        item_entity_map=item_entity_map
    )
