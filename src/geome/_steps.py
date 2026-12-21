"""geome's annchain step (``pip install geome[annchain]``): an AnnData's graphs as one dataset per split."""

from __future__ import annotations

from annchain_core import step
from anndata import AnnData
from anndata.acc import A, AdRef, GraphAcc, LayerAcc

from .dataset import GraphDataset, _array, _node_attrs, _obs_column


def _refs(f):
    """A ``node_attrs`` value as ``GraphDataset`` takes it: a field or a list of them, JSON lists made references."""
    if not isinstance(f, list | tuple):
        return f  # an anndata.acc reference or a dotted string
    if len(f) > 0 and (f[0] is None or isinstance(f[0], str)):
        return A.from_json(list(f))  # one field, e.g. ["obs", "age"]
    return [A.from_json(list(g)) if isinstance(g, list | tuple) else g for g in f]


def _check_params(
    by: list[AdRef], split_key: AdRef, x: LayerAcc, edges: GraphAcc, y: AdRef | None, node_attrs: dict | None
) -> None:
    """Raise, before anything runs, unless each field is in the slot ``GraphDataset`` reads it from."""
    for f in [*by, split_key, *([] if y is None else [y])]:
        _obs_column(f)
    _array(x, "layers")
    _array(edges, "obsp")
    _node_attrs({attr: _refs(f) for attr, f in (node_attrs or {}).items()})


@step(
    "geome:graph_datasets",
    reads={"adata": ["by", "split_key", "x", "edges", "y"]},
    reads_all=("adata",),
    outputs={"train": GraphDataset, "val": GraphDataset, "test": GraphDataset | None},
    validate_params=_check_params,
)
def graph_datasets(
    adata: AnnData,
    *,
    by: list[AdRef],
    split_key: AdRef,
    x: LayerAcc = A.X,
    edges: GraphAcc = A.obsp["spatial_connectivities"],
    y: AdRef | None = None,
    node_attrs: dict[str, object] | None = None,
):
    """Per split, a :class:`GraphDataset` of ``adata`` (in memory or backed): a graph per value of ``[split_key, *by]``.

    ``node_attrs`` maps graph attributes to further per-cell fields: a whole array, or obs columns (one, or a list of
    them), as :class:`GraphDataset` takes them, or their JSON lists. ``test`` is None when no cell is in the test split.

    Examples
    --------
    - {step: "geome:graph_datasets", inputs: {adata: sorted}, by: [[obs, sample]], split_key: [obs, split], y: [obs, cell_type]}
    """
    present = set(adata[split_key].astype(str))
    kwargs = {"by": [split_key, *by], "x": x, "edges": edges, "y": y, "split_key": split_key}
    kwargs["node_attrs"] = {attr: _refs(f) for attr, f in (node_attrs or {}).items()}
    datasets = {s: GraphDataset(adata, split=s, **kwargs) for s in ("train", "val")}
    datasets["test"] = GraphDataset(adata, split="test", **kwargs) if "test" in present else None
    return datasets
