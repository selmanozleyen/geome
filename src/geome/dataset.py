"""One PyG graph per value of some ``obs`` columns, read straight from an AnnData or a zarr store."""

from __future__ import annotations

import asyncio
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
from anndata_utils import read_anndata
from torch_geometric.data import Data
from torch_geometric.data import Dataset as PygDataset
from torch_geometric.utils import from_scipy_sparse_matrix
from zarr.core.sync import sync
from zarr.storage import StoreLike

from ._annbatch import CSRContainer, CSRDatasetElems, _fetch_data_dense, _fetch_data_sparse

_ZARRS = {"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}
"""The zarr setting a store's arrays are opened with: the zarrs (Rust) codec pipeline, which reads sharded stores
much faster than zarr's default. Every other setting is the caller's. An array keeps the pipeline it was opened
with, also when pickled to a worker, so no global zarr setting changes."""

Field = AdRef | LayerAcc | MultiAcc | GraphAcc | str
"""An :mod:`anndata.acc` reference (``A.X``, ``A.layers["k"]``, ``A.obsm["k"]``, ``A.obsp["k"]``, ``A.obs["c"]``)
or its dotted string (``"layers.k"``). Where a field names one slot's entry (``y``, ``by``, ``edges``, the items
of a ``node_attrs`` list), a bare name is that entry (``"ct"`` for ``A.obs["ct"]``)."""


class ZarrCSR:
    """A zarr CSR matrix: ``indptr`` held in memory, ``data`` and ``indices`` read as runs of rows."""

    def __init__(self, group: zarr.Group):
        self.data, self.indices = group["data"], group["indices"]
        self.indptr = group["indptr"][:]
        self.width = int(group.attrs["shape"][1])

    @property
    def elems(self) -> CSRDatasetElems:
        """What annbatch's sparse fetch reads from."""
        return CSRDatasetElems(self.indptr, self.indices._async_array, self.data._async_array)


async def _gather(coroutines: list) -> list:
    """Await ``coroutines`` together; call through ``zarr.core.sync.sync`` so they run on zarr's event loop."""
    return await asyncio.gather(*coroutines)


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


_OWN = frozenset({"x", "y", "edge_index", "row", "batch", "ptr"})
"""Attributes a graph has already, or that PyG adds to a batch of graphs."""


def _node_attrs(
    node_attrs: Mapping[str, Field | Sequence[Field]],
) -> tuple[dict[str, list[str]], dict[str, tuple[Field, str]]]:
    """``(columns, arrays)``: per attribute, its obs columns in order, or ``(reference, key)`` of its whole array.

    A list holds obs columns only, so an attribute is never stacked from several arrays.
    """
    columns, arrays = {}, {}
    for attr, field in node_attrs.items():
        if attr in _OWN:
            raise ValueError(f"node_attrs: {attr!r} is an attribute every graph has; pick another name.")
        if isinstance(field, list | tuple):
            try:
                columns[attr] = [_obs_column(f) for f in field]
            except ValueError:
                raise ValueError(
                    f"node_attrs[{attr!r}]: a list holds obs columns only, got {field!r}; "
                    "give any other array an attribute of its own."
                ) from None
            if len(columns[attr]) == 0:
                raise ValueError(f"node_attrs[{attr!r}] is an empty list.")
        elif A.to_json(_ref(field))[0] == "obs":
            columns[attr] = [_obs_column(field)]
        else:
            ref, key = _array(field)
            if key.split("/")[0] not in ("X", "layers", "obsm"):
                raise ValueError(f"node_attrs[{attr!r}] takes X, a layer, an obsm entry or obs columns, got {field!r}.")
            arrays[attr] = ref, key
    return columns, arrays


def _obs_column_values(obs: pd.DataFrame, attr: str, name: str) -> tuple[np.ndarray, list[str] | None]:
    """``(float32 values, None)`` of a numeric column, or ``(codes, categories)`` of any other, made categorical."""
    if name not in obs.columns:
        raise KeyError(f"node_attrs[{attr!r}]: obs has no column {name!r}.")
    column = obs[name]
    if pd.api.types.is_numeric_dtype(column):  # False for a categorical column, also of numbers
        return column.to_numpy(np.float32, na_value=np.nan), None
    column = column.astype("category")
    return column.cat.codes.to_numpy(), [str(c) for c in column.cat.categories]


def _one_hot(codes: np.ndarray, n: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(torch.from_numpy(codes.astype(np.int64)), n).float()


def _dense(block) -> np.ndarray:
    return np.asarray(block.toarray() if sp.issparse(block) else block)


def _hint(path: str) -> str:
    """What to do about a missing array at ``path``: for an obsp graph, how to build it."""
    return (
        " Build it per graph, e.g. sq.gr.spatial_neighbors_radius(adata, library_key=...)." if "obsp/" in path else ""
    )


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
    ``node_attrs`` entry.

    Parameters
    ----------
    source
        An AnnData (in memory, backed or lazy), or a zarr AnnData store: its path, a :class:`zarr.Group`, or any
        zarr store. Of a store, only the fields used are read, with :func:`anndata_utils.read_anndata`, and its
        arrays stay in the store. In a store every graph must be one contiguous run of rows (rows sorted by
        ``by``), so that a graph is read as one slice per array. A backed AnnData's arrays in zarr are read as a store's are when its
        graphs are contiguous runs too. These arrays keep the zarr settings in effect when the dataset is made,
        e.g. zarrs' file handle cache:
        ``with zarr.config.set({"codec_pipeline.file_handle_cache_size": 64}): GraphDataset(...)``.
    by
        ``obs`` column, or columns, whose values define the graphs (names, ``A.obs["c"]`` or ``"obs.c"``).
    x
        Node features: ``A.X``, ``A.layers["k"]`` or their dotted strings (``"X"``, ``"layers.k"``). Its width is
        ``num_node_features``, the number of ``var_names``.
    y
        Optional categorical ``obs`` column (``"ct"``, ``A.obs["ct"]`` or ``"obs.ct"``), one-hot over all of its
        categories, so every split has the same columns. Every cell in a graph needs a value.
    node_attrs
        ``{attribute: field}`` further per-cell attributes. A field is a whole array (X, a layer, an obsm entry such
        as ``A.obsm["latent"]``), or obs columns: one, or a list (``A.obs[["age", "dose"]]``, ``["age", "dose"]``)
        stacked as ``[N, width]`` float32 columns in that order. A numeric column is one column; any other is one-hot
        over all of its categories (made categorical, as ``y`` is). A list holds obs columns only. Every cell in a
        graph needs a value in each of these columns. ``node_attr_names`` names the columns.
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
        node_attrs: Mapping[str, Field | Sequence[Field]] | None = None,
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
        x_ref, self.x_key = _array(x, "layers")
        edges_ref, self.edges_key = _array(edges, "obsp", bare=True)
        columns, arrays = _node_attrs(node_attrs or {})
        from_store = not isinstance(source, AnnData)
        if from_store:  # only the fields used, its arrays left in the store
            obs_columns = [
                *by,
                *([_obs_column(y)] if y is not None else []),
                *(c for cs in columns.values() for c in cs),
            ]
            fields = [x_ref, edges_ref, *(ref for ref, _ in arrays.values()), *(A.obs[c] for c in obs_columns)]
            try:
                with zarr.config.set(_ZARRS):
                    source = read_anndata(source, fields=fields, backed_fields=True, ignore_obs_names=True)
            except KeyError as e:
                raise KeyError(f"{e.args[0]}{_hint(self.edges_key)}") from None
        self.adata = source
        obs, var_names = source.obs, source.var_names
        obs = obs.to_memory() if hasattr(obs, "to_memory") else obs  # anndata's read_lazy: xarray-backed obs
        self._arrays = {attr: key for attr, (_, key) in arrays.items()}
        self._columns = {
            attr: [_obs_column_values(obs, attr, name) for name in names] for attr, names in columns.items()
        }
        self.node_attr_names = {
            attr: [n for name, (_, cats) in zip(names, self._columns[attr], strict=True)
                   for n in ([name] if cats is None else [f"{name}={c}" for c in cats])]
            for attr, names in columns.items()
        }  # fmt: skip
        """Per attribute made of obs columns, its columns' names: ``"age"``, or ``"ct=B"`` for a one-hot column."""
        refs = {self.x_key: x_ref, self.edges_key: edges_ref, **{key: ref for ref, key in arrays.values()}}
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
        self._contiguous = all(r[-1] - r[0] + 1 == len(r) for r in self._rows)
        if from_store and not self._contiguous:
            raise ValueError(
                f"{source} is not ordered by {by}: a graph's rows are not contiguous, so it cannot be read as "
                "a slice. Write the store with its rows sorted by those columns."
            )
        if self._contiguous:  # arrays backed in zarr, a store's or a backed AnnData's, are read in batches
            with zarr.config.set(_ZARRS):
                self._elements = {key: _on_zarr(elem) for key, elem in self._elements.items()}
        self.var_names = [str(v) for v in var_names]
        self.class_names = self._codes = None
        values = [  # (what, column, values or codes, categories): each needs a value in every graph cell
            (f"node_attrs[{attr!r}]", name, *part)
            for attr, names in columns.items()
            for name, part in zip(names, self._columns[attr], strict=True)
        ]
        if y is not None:
            name = _obs_column(y)
            column = obs[name].astype("category")
            self.class_names = [str(c) for c in column.cat.categories]
            self._codes = column.cat.codes.to_numpy()
            values.insert(0, ("y", name, self._codes, self.class_names))
        in_graphs = np.concatenate([np.empty(0, int), *self._rows])
        for what, name, a, cats in values:
            if (missing := int((np.isnan(a[in_graphs]) if cats is None else a[in_graphs] < 0).sum())) > 0:
                raise ValueError(f"{what}: {missing} cells in the graphs have no {name!r} value; drop or label them.")

    def _element(self, path: str, ref: Field):
        try:
            return ref.get(self.adata)
        except KeyError:
            raise KeyError(f"the source has no {path!r}.{_hint(path)}") from None

    def _read_batch(self, rows: list[np.ndarray]) -> dict[str, list]:
        """For each array, one block per graph in ``rows``.

        Every array in zarr (a store's, or a backed AnnData's whose graphs are contiguous) is read once for the
        whole batch: the graphs' row ranges, merged where they touch, as one selection, and all arrays' selections
        awaited together. Others, one slice per graph.
        """
        keys = [self.x_key, self.edges_key, *self._arrays.values()]
        out = {key: [self._read(key, r) for r in rows] for key in keys if not self._batched(key)}
        keys = [key for key in keys if self._batched(key)]
        if len(keys) == 0:
            return out
        order = np.argsort([int(r[0]) for r in rows], kind="stable")  # read in store order
        ordered = [rows[i] for i in order]
        every = np.concatenate(ordered)  # ascending, as the graphs are disjoint runs of rows
        bounds = np.cumsum([len(r) for r in ordered])[:-1]
        reads, fetches = {}, []
        for key in keys:
            elem = self._elements[key]
            if isinstance(elem, zarr.Array):
                reads[key] = np.empty((len(every), *elem.shape[1:]), dtype=elem.dtype)
                fetches.append(_fetch_data_dense(elem, every, reads[key]))
            else:
                counts = elem.indptr[every + 1] - elem.indptr[every]
                nnz = int(counts.sum())
                buffers = np.empty(nnz, elem.data.dtype), np.empty(nnz, elem.indices.dtype), np.r_[0, np.cumsum(counts)]
                reads[key] = CSRContainer(buffers, (len(every), elem.width), elem.data.dtype)
                fetches.append(_fetch_data_sparse(elem.elems, every, reads[key]))
        sync(_gather(fetches))
        for key in keys:
            read = reads[key]
            if isinstance(read, CSRContainer):
                read = sp.csr_matrix(read.elems, shape=read.shape)
            blocks = [read[a:b] for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(every)], strict=True)]
            if key == self.edges_key:  # a graph's own columns, as a sparse matrix
                blocks = [sp.csr_matrix(b[:, int(r[0]) : int(r[-1]) + 1]) for b, r in zip(blocks, ordered, strict=True)]
            out[key] = [None] * len(rows)
            for j, i_row in enumerate(order):
                out[key][i_row] = blocks[j]
        return out

    def _batched(self, key: str) -> bool:
        return self._contiguous and isinstance(self._elements[key], zarr.Array | ZarrCSR)

    def _read(self, path: str, rows: np.ndarray):
        elem = self._elements[path]
        a, b = int(rows[0]), int(rows[-1]) + 1
        selection = slice(a, b) if b - a == len(rows) else rows
        is_graph = path == self.edges_key
        if is_graph and isinstance(elem, zarr.Array):
            return sp.csr_matrix(elem.oindex[selection, selection])
        block = elem[selection]
        block = block.compute() if hasattr(block, "compute") else block  # a lazy (dask) AnnData
        return sp.csr_matrix(block)[:, selection] if is_graph else block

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
                data.y = _one_hot(self._codes[r], len(self.class_names))
            for attr, key in self._arrays.items():
                data[attr] = torch.tensor(_dense(blocks[key][k]))
            for attr, parts in self._columns.items():
                data[attr] = torch.cat(
                    [
                        torch.from_numpy(a[r]).unsqueeze(1) if cats is None else _one_hot(a[r], len(cats))
                        for a, cats in parts
                    ],
                    dim=1,
                )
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
