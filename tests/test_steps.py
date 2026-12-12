import pytest
import torch

pytest.importorskip("annchain_anndata")  # geome[annchain], Python >= 3.13

from annchain import InputPaths, Plan, PlanError

from geome import GraphDataset
from geome._steps import graph_datasets

BY = ["split", "sample"]


def _same(a: GraphDataset, b: GraphDataset):
    assert len(a) == len(b)
    for g, h in zip(a, b, strict=True):
        for key in ("x", "edge_index", "y", "row"):
            assert torch.equal(g[key], h[key]), key


def test_a_plan_gives_the_datasets_of_each_split(store):
    params = {"by": [["obs", "sample"]], "split_key": ["obs", "split"], "y": ["obs", "ct"]}
    load = {"step": "anndata:load", "inputs": {"source": "source"}, "backed": [["layers", None]]}
    out = Plan(
        {"source": InputPaths(store)}, [load, {"step": "geome:graph_datasets", "inputs": {"adata": "adata"}, **params}]
    ).run()

    for split in ("train", "val", "test"):
        _same(out[split], GraphDataset(store, by=BY, y="ct", split=split, split_key="split"))
    assert out["train"]._batched("X")  # a backed AnnData is read in batches, as its store is


def test_no_test_split_gives_none(adata):
    adata = adata[adata.obs["split"] != "test"].copy()
    out = graph_datasets(adata, by=[["obs", "sample"]], split_key=["obs", "split"])
    assert out["test"] is None and len(out["train"]) == 3 and len(out["val"]) == 1


@pytest.mark.parametrize(
    ("param", "value", "slot"),
    [("x", ["obs", "ct"], "layers"), ("edges", ["obsm", "spatial"], "obsp"), ("by", [["layers", "log1p"]], "obs")],
)
def test_fields_in_the_wrong_slot_are_refused_before_anything_runs(store, monkeypatch, param, value, slot):
    params = {"by": [["obs", "sample"]], "split_key": ["obs", "split"], param: value}
    load = {"step": "anndata:load", "inputs": {"source": "source"}}
    with pytest.raises(PlanError, match=rf"step 2 \(geome:graph_datasets\): .*{slot}"):
        Plan(
            {"source": InputPaths(store)},
            [load, {"step": "geome:graph_datasets", "inputs": {"adata": "adata"}, **params}],
        ).run()
