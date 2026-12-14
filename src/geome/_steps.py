"""geome's annchain step (``pip install geome[annchain]``): an AnnData's graphs as one dataset per split."""

from __future__ import annotations

from annchain import step
from annchain.fields import ALL_FIELDS, Field
from anndata import AnnData
from anndata.acc import A

from .dataset import GraphDataset, _array, _node_attrs, _obs_column


def _ref(f: Field | None):
    return None if f is None else A.from_json(list(f))


def _refs(f):
    """A ``node_attrs`` value as ``GraphDataset`` takes it: a field or a list of them, JSON lists made references."""
    if not isinstance(f, list | tuple):
        return f  # an anndata.acc reference or a dotted string
    if len(f) > 0 and (f[0] is None or isinstance(f[0], str)):
        return _ref(f)  # one field, e.g. ["obs", "age"]
    return [_ref(g) if isinstance(g, list | tuple) else g for g in f]


def _check_params(p: dict) -> None:
    """Raise, before anything runs, unless each field is in the slot ``GraphDataset`` reads it from."""
    for f in [*p["by"], p["split_key"], *([] if p["y"] is None else [p["y"]])]:
        _obs_column(_ref(f))
    _array(_ref(p["x"]), "layers")
    _array(_ref(p["edges"]), "obsp")
    _node_attrs({attr: _refs(f) for attr, f in (p["node_attrs"] or {}).items()})


@step(
    "geome:graph_datasets",
    reads={"adata": [ALL_FIELDS, "by", "split_key", "x", "edges", "y"]},
    outputs={"train": GraphDataset, "val": GraphDataset, "test": GraphDataset | None},
    validate_params=_check_params,
)
def graph_datasets(
    adata: AnnData,
    *,
    by: list[Field],
    split_key: Field,
    x: Field = ("layers", None),
    edges: Field = ("obsp", "spatial_connectivities"),
    y: Field | None = None,
    node_attrs: dict[str, Field | list[Field]] | None = None,
):
    """Per split, a :class:`GraphDataset` of ``adata`` (in memory or backed): a graph per value of ``[split_key, *by]``.

    ``node_attrs`` maps graph attributes to further per-cell fields: a whole array, or obs columns (one, or a list of
    them), as :class:`GraphDataset` takes them. ``test`` is None when no cell is in the test split.
    """
    split = _ref(split_key)
    present = set(adata[split].astype(str))
    kwargs = {"by": [split, *map(_ref, by)], "x": _ref(x), "edges": _ref(edges), "y": _ref(y), "split_key": split}
    kwargs["node_attrs"] = {attr: _refs(f) for attr, f in (node_attrs or {}).items()}
    datasets = {s: GraphDataset(adata, split=s, **kwargs) for s in ("train", "val")}
    datasets["test"] = GraphDataset(adata, split="test", **kwargs) if "test" in present else None
    return datasets
