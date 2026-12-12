"""One PyG graph per value of some ``obs`` columns, read straight from an AnnData or a zarr store."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import zarr
from anndata import AnnData
from anndata.abc import CSRDataset
from anndata.acc import A, AdRef, GraphAcc, LayerAcc, MultiAcc
from anndata.io import read_elem
from torch_geometric.data import Data
from torch_geometric.data import Dataset as PygDataset
from torch_geometric.utils import from_scipy_sparse_matrix
from zarr.core.sync import sync
from zarr.storage import StoreLike

from ._zarr import ZarrCSR, gather, read_runs, runs

_ZARRS = {"codec_pipeline.path": "zarrs.ZarrsCodecPipeline", "codec_pipeline.file_handle_cache_size": 32}
"""zarr settings a store's arrays are opened with: the zarrs (Rust) codec pipeline, which reads sharded stores
much faster than zarr's default (``file_handle_cache_size`` is for zarrs versions that keep files open between
reads; others ignore it). An array keeps the pipeline it was opened with, also when pickled to a worker, so no
global zarr setting changes."""

Field = AdRef | LayerAcc | MultiAcc | GraphAcc | str
"""An :mod:`anndata.acc` reference (``A.X``, ``A.layers["k"]``, ``A.obsm["k"]``, ``A.obsp["k"]``, ``A.obs["c"]``)
or its dotted string (``"layers.k"``). Where a field names one slot's entry (``y``, ``by``, ``edges``), a bare
name is that entry (``"ct"`` for ``A.obs["ct"]``)."""


def _on_zarr(elem):
    """``elem`` reopened with :data:`_ZARRS` for batched reads if a backed AnnData holds it in zarr, else as it is."""
    if isinstance(elem, zarr.Array):
        return zarr.open_array(elem.store, path=elem.path, mode="r")
    if isinstance(elem, CSRDataset) and isinstance(elem.group, zarr.Group):
        return ZarrCSR(zarr.open_group(elem.group.store, path=elem.group.path, mode="r"))
    return elem


def _ref(field: Field, slot: str | None = None):
    """``field`` as an :mod:`anndata.acc` reference; a bare name is an entry of ``slot``."""
    if not isinstance(field, str):
        return field
    if slot is not None and field.split(".", 1)[0] not in A.ATTRS:  # a bare name, which may contain dots
        return getattr(A, slot)[field]
    return A.resolve(field)


def _array(field: Field, slot: str | None = None, *, bare: bool = False) -> tuple[Field, str]:
    """``(reference, key)`` of a whole array of ``slot`` (any slot if None).

    The key is its path in a zarr store (``"X"``, ``"layers/k"``, ...). With ``bare``, a bare name is an entry
    of ``slot``.
    """
    ref = _ref(field, slot if bare else None)
    parts = A.to_json(ref)
    if len(parts) != 2:
        raise ValueError(f"{field!r} refers to part of an array ({parts}); a whole array is needed.")
    if slot is not None and parts[0] != slot:
        raise ValueError(f"expected an {slot} field, got {field!r}")
    return ref, "X" if parts == ["layers", None] else "/".join(parts)


def _obs_column(field: Field) -> str:
    """An ``obs`` column name from a bare name, ``A.obs["c"]`` or ``"obs.c"``."""
    slot, name = A.to_json(_ref(field, "obs"))[:2]
    if slot != "obs":
        raise ValueError(f"expected an obs column, got {field!r}")
    return name


def _dense(block) -> np.ndarray:
    return np.asarray(block.toarray() if sp.issparse(block) else block)


def graph_rows(obs: pd.DataFrame, by: Sequence[str]) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """``(keys, rows)``: one graph per value (combination) of ``by``, in category order.

    ``keys`` has one row of ``by`` values per graph; ``rows[i]`` are graph ``i``'s ascending row positions.
    Rows with a missing ``by`` value are in no graph.
    """
    frame = pd.DataFrame({k: obs[k].astype("category") for k in by})
    groups = frame.groupby(list(by), observed=True, sort=True).indices
    keys = pd.DataFrame([k if isinstance(k, tuple) else (k,) for k in groups], columns=list(by))
    return keys, [np.asarray(r) for r in groups.values()]


class GraphDataset(PygDataset):
    """One :class:`~torch_geometric.data.Data` per value of the ``by`` columns of ``obs``.

    Each graph has ``x`` (``[N, G]`` float32), ``edge_index`` from the graph's block of ``obsp[edges]``,
    ``row`` (the cells' row positions in ``source``), a one-hot ``y`` if ``y`` is given, and one attribute per
    ``extra`` entry.

    Parameters
    ----------
    source
        An AnnData (in memory, backed or lazy), or a zarr AnnData store: its path, a :class:`zarr.Group`, or any
        zarr store, e.g. a read-only store over kerchunk references. In a store every graph must be one
        contiguous run of rows (rows sorted by ``by``), so that a graph is read as one slice per array. A backed
        AnnData's arrays in zarr are read as a store's are when its graphs are contiguous runs too.
    by
        ``obs`` column, or columns, whose values define the graphs (names, ``A.obs["c"]`` or ``"obs.c"``).
    x
        Node features: ``A.X``, ``A.layers["k"]`` or their dotted strings (``"X"``, ``"layers.k"``). Its width is
        ``num_node_features``, the number of ``var_names``.
    y
        Optional categorical ``obs`` column (``"ct"``, ``A.obs["ct"]`` or ``"obs.ct"``), one-hot over all of its
        categories, so every split has the same columns. Every cell in a graph needs a value.
    extra
        ``{attribute: field}`` further per-cell arrays, e.g. ``{"emb": A.obsm["latent"]}``.
    split
        Keep only the graphs whose ``split_key`` value is ``split`` (e.g. ``"train"``). None keeps all.
    split_key
        The ``by`` column holding the split, e.g. ``by=["split", "sample"]``.
    edges
        The ``obsp`` matrix holding the graphs (``A.obsp["k"]``, ``"obsp.k"`` or the key), built per graph: with no
        edge between graphs, e.g. squidpy's ``spatial_neighbors_radius(adata, library_key=...)`` with a column
        naming each graph as the library.
    """

    def __init__(
        self,
        source: AnnData | str | os.PathLike | zarr.Group | StoreLike,
        *,
        by: Field | Sequence[Field],
        x: Field = "X",
        y: Field | None = None,
        extra: Mapping[str, Field] | None = None,
        split: str | None = None,
        split_key: Field = "split",
        edges: Field = "spatial_connectivities",
    ):
        super().__init__(root=None)
        by = [_obs_column(c) for c in ([by] if isinstance(by, str | AdRef) else by)]
        split_key = _obs_column(split_key)
        if split is not None and split_key not in by:
            raise ValueError(
                f"split needs {split_key!r} among the by columns (e.g. by=[{split_key!r}, ...]); got {by}."
            )
        if isinstance(source, AnnData):
            self.adata, self.store = source, None
            obs, var_names = source.obs, source.var_names
            obs = obs.to_memory() if hasattr(obs, "to_memory") else obs  # anndata's read_lazy: xarray-backed obs
        else:
            group = source if isinstance(source, zarr.Group) else zarr.open_group(source, mode="r")
            self.adata, self.store = None, group
            obs, var_names = read_elem(self.store["obs"]), read_elem(self.store["var"]).index
        x_ref, self.x_key = _array(x, "layers")
        edges_ref, self.edges_key = _array(edges, "obsp", bare=True)
        extra_refs = {attr: _array(f) for attr, f in (extra or {}).items()}
        self.extra = {attr: key for attr, (_, key) in extra_refs.items()}
        refs = {self.x_key: x_ref, self.edges_key: edges_ref, **{key: ref for ref, key in extra_refs.values()}}
        with zarr.config.set(_ZARRS):
            self._elements = {key: self._element(key, ref) for key, ref in refs.items()}
        keys, rows = graph_rows(obs, by)
        if split is None:
            keep = np.ones(len(rows), bool)
        else:
            values = keys[split_key].astype(str)
            if split not in set(values):
                raise ValueError(f"no graph has {split_key}={split!r}; the values are {sorted(set(values))}.")
            keep = (values == split).to_numpy()
        self._rows = [r for r, k in zip(rows, keep, strict=True) if k]
        contiguous = all(len(r) == 0 or r[-1] - r[0] + 1 == len(r) for r in self._rows)
        if self.store is not None and not contiguous:
            raise ValueError(
                f"{source} is not ordered by {by}: a graph's rows are not contiguous, so it cannot be read as "
                "a slice. Write the store with its rows sorted by those columns."
            )
        if self.store is None and contiguous:  # a backed AnnData's zarr arrays are read as a store's are
            with zarr.config.set(_ZARRS):
                self._elements = {key: _on_zarr(elem) for key, elem in self._elements.items()}
        self.var_names = [str(v) for v in var_names]
        self.class_names = self._codes = None
        if y is not None:
            name = _obs_column(y)
            column = obs[name].astype("category")
            self.class_names = [str(c) for c in column.cat.categories]
            self._codes = column.cat.codes.to_numpy()
            if (missing := int((self._codes[np.concatenate([np.empty(0, int), *self._rows])] < 0).sum())) > 0:
                raise ValueError(f"y: {missing} cells in the graphs have no {name!r} value; drop or label them.")

    def _element(self, path: str, ref: Field):
        if self.store is None:
            try:
                elem = ref.get(self.adata)
            except KeyError:
                elem = None
        else:
            elem = self.store[path] if path in self.store else None
            encoding = None if elem is None else elem.attrs.get("encoding-type")
            if encoding == "csr_matrix":
                elem = ZarrCSR(elem)
            elif elem is not None and not isinstance(elem, zarr.Array):
                raise TypeError(f"{path!r} is a {encoding}; a store's arrays must be dense or CSR.")
        if elem is None:
            hint = (
                " Build it per graph, e.g. sq.gr.spatial_neighbors_radius(adata, library_key=...)."
                if "obsp/" in path
                else ""
            )
            raise KeyError(f"the source has no {path!r}.{hint}")
        return elem

    def _read_batch(self, rows: list[np.ndarray]) -> dict[str, list]:
        """For each array, one block per graph in ``rows``.

        Every array in zarr (a store's, or a backed AnnData's whose graphs are contiguous) is read once for the
        whole batch: the graphs' row ranges, merged where they touch, as one selection, and all arrays' selections
        awaited together. Others, one slice per graph.
        """
        keys = [self.x_key, self.edges_key, *self.extra.values()]
        out = {key: [self._read(key, r) for r in rows] for key in keys if not self._batched(key)}
        keys = [key for key in keys if self._batched(key)]
        if len(keys) == 0:
            return out
        order = np.argsort([int(r[0]) for r in rows], kind="stable")  # read in store order
        ordered = [rows[i] for i in order]
        merged = runs(np.asarray([int(r[0]) for r in ordered]), np.asarray([int(r[-1]) + 1 for r in ordered]))
        every = np.concatenate(ordered)
        bounds = np.cumsum([len(r) for r in ordered])[:-1]
        coroutines, plan = [], []
        for key in keys:
            elem = self._elements[key]
            plan.append((key, elem, len(coroutines)))
            if isinstance(elem, zarr.Array):
                coroutines.append(read_runs(elem, merged, 0))
            else:
                nnz = [(int(elem.indptr[a]), int(elem.indptr[b])) for a, b in merged]
                coroutines += [read_runs(elem.data, nnz, 0), read_runs(elem.indices, nnz, 0)]
        results = sync(gather(coroutines))
        for key, elem, i in plan:
            if isinstance(elem, zarr.Array):
                blocks = np.split(results[i], bounds)
                if key.startswith("obsp/"):  # a dense graph: its own columns, as a sparse matrix
                    blocks = [
                        sp.csr_matrix(b[:, int(r[0]) : int(r[-1]) + 1]) for b, r in zip(blocks, ordered, strict=True)
                    ]
            else:
                data, indices = results[i], results[i + 1]
                counts = np.split(elem.indptr[every + 1] - elem.indptr[every], bounds)
                blocks, offset = [], 0
                for r, c in zip(ordered, counts, strict=True):
                    ptr = np.r_[0, np.cumsum(c)]
                    end = offset + ptr[-1]
                    block = sp.csr_matrix((data[offset:end], indices[offset:end], ptr), shape=(len(r), elem.width))
                    blocks.append(block[:, int(r[0]) : int(r[-1]) + 1] if key.startswith("obsp/") else block)
                    offset = end
            out[key] = [None] * len(rows)
            for j, i_row in enumerate(order):
                out[key][i_row] = blocks[j]
        return out

    def _batched(self, key: str) -> bool:
        return isinstance(self._elements[key], zarr.Array | ZarrCSR)

    def _read(self, path: str, rows: np.ndarray):
        elem = self._elements[path]
        a, b = int(rows[0]), int(rows[-1]) + 1
        contiguous = b - a == len(rows)
        block = elem[a:b] if contiguous else elem[rows]
        block = block.compute() if hasattr(block, "compute") else block  # a lazy (dask) AnnData
        if path.startswith("obsp/"):
            block = sp.csr_matrix(block)
            return block[:, a:b] if contiguous else block[:, rows]
        return block

    def len(self) -> int:
        """Number of graphs."""
        return len(self._rows)

    # PyG reads graphs to answer these; here they are metadata.
    @property
    def num_node_features(self) -> int:
        """Width of ``x``: the number of genes."""
        return len(self.var_names)

    @property
    def num_classes(self) -> int:
        """Width of the one-hot ``y``, 0 without ``y``."""
        return 0 if self.class_names is None else len(self.class_names)

    def get(self, idx: int) -> Data:
        """Graph ``idx``."""
        return self._graphs([idx])[0]

    def __getitems__(self, indices: Sequence[int]) -> list[Data]:
        """The graphs at ``indices``, read together (what a DataLoader calls per batch), with ``transform``."""
        graphs = self._graphs([self.indices()[i] for i in indices])
        return graphs if self.transform is None else [self.transform(d) for d in graphs]

    def _graphs(self, ids: Sequence[int]) -> list[Data]:
        rows = [self._rows[i] for i in ids]
        blocks = self._read_batch(rows)
        out = []
        for k, r in enumerate(rows):
            data = Data(
                x=torch.tensor(
                    _dense(blocks[self.x_key][k]), dtype=torch.float32
                ),  # a copy: never a view of the source
                edge_index=from_scipy_sparse_matrix(blocks[self.edges_key][k])[0],
                row=torch.from_numpy(r.astype(np.int64)),
            )
            if self._codes is not None:
                codes = torch.from_numpy(self._codes[r].astype(np.int64))
                data.y = torch.nn.functional.one_hot(codes, len(self.class_names)).float()
            for attr, key in self.extra.items():
                data[attr] = torch.tensor(_dense(blocks[key][k]))
            out.append(data)
        return out

    def label_counts(self, level: str = "node") -> np.ndarray:
        """Per-category counts over this dataset's graphs: cells (``"node"``) or graphs by majority (``"graph"``)."""
        if level not in ("node", "graph"):
            raise ValueError(f"level must be 'node' or 'graph', got {level!r}.")
        if self._codes is None:
            raise ValueError("label_counts needs y.")
        c = len(self.class_names)
        per_graph = np.stack([np.bincount(self._codes[self._rows[i]], minlength=c) for i in self.indices()])
        if level == "node":
            return per_graph.sum(axis=0).astype(np.float64)
        return np.bincount(per_graph.argmax(axis=1), minlength=c).astype(np.float64)
