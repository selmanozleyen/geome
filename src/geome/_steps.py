"""geome's annchain step (``pip install geome[annchain]``): an AnnData's graphs as one dataset per split."""

from __future__ import annotations

from annchain import step
from annchain.fields import ALL_FIELDS, Field
from anndata import AnnData
from anndata.acc import A

from .dataset import GraphDataset, _array, _obs_column


def _ref(f: Field | None):
    return None if f is None else A.from_json(list(f))


def _check_params(p: dict) -> None:
    """Raise, before anything runs, unless each field is in the slot ``GraphDataset`` reads it from."""
    for f in [*p["by"], p["split_key"], *([] if p["y"] is None else [p["y"]])]:
        _obs_column(_ref(f))
    _array(_ref(p["x"]), "layers")
    _array(_ref(p["edges"]), "obsp")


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
    extra: dict[str, Field] | None = None,
):
    """Per split, a :class:`GraphDataset` of ``adata`` (in memory or backed): a graph per value of ``[split_key, *by]``.

    ``extra`` maps graph attributes to further per-cell arrays. ``test`` is None when no cell is in the test split.
    """
    split = _ref(split_key)
    present = set(adata[split].astype(str))
    kwargs = {"by": [split, *map(_ref, by)], "x": _ref(x), "edges": _ref(edges), "y": _ref(y), "split_key": split}
    kwargs["extra"] = {attr: _ref(f) for attr, f in (extra or {}).items()}
    datasets = {s: GraphDataset(adata, split=s, **kwargs) for s in ("train", "val")}
    datasets["test"] = GraphDataset(adata, split="test", **kwargs) if "test" in present else None
    return datasets
