import pytest
import torch

pytest.importorskip("annchain")  # geome[annchain], Python >= 3.13

from annchain_core import InputPaths, Plan, PlanError
from anndata.acc import A

from geome import GraphDataset

BY = ["split", "sample"]


def _same(a: GraphDataset, b: GraphDataset):
    assert len(a) == len(b)
    for g, h in zip(a, b, strict=True):
        for key in ("x", "edge_index", "y", "row"):
            assert torch.equal(g[key], h[key]), key


def test_a_plan_gives_the_datasets_of_each_split(store):
    params = {"by": [["obs", "sample"]], "split_key": ["obs", "split"], "y": ["obs", "ct"]}
    load = {"step": "anndata:load", "inputs": {"source": "source"}, "backed": [["layers", None]]}
    step = {"step": "geome:graph_datasets", "inputs": {"adata": "adata"}, **params}
    out = Plan({"source": InputPaths(store)}, [load, step], returns=dict.fromkeys(("train", "val", "test"))).run()

    for split in ("train", "val", "test"):
        _same(out[split], GraphDataset(store, by=BY, y="ct", split=split, split_key="split"))
    assert out["train"]._batched("X")  # a backed AnnData is read in batches, as its store is


def graph_datasets(adata, **params) -> dict:
    """The step's outputs, run alone in a plan (annchain runs steps only in plans)."""
    step = {"step": "geome:graph_datasets", "inputs": {"adata": "adata"}, **params}
    return Plan({"adata": adata}, [step], returns=dict.fromkeys(("train", "val", "test"))).run()


def test_node_attrs_take_an_array_or_a_list_of_obs_columns(adata):
    attrs = {"cov": [["obs", "source_row"], ["obs", "ct"]], "emb": ["obsm", "latent"]}
    out = graph_datasets(adata, by=[["obs", "sample"]], split_key=["obs", "split"], node_attrs=attrs)

    direct = GraphDataset(adata, by=BY, split="train", node_attrs={"cov": ["source_row", "ct"], "emb": "obsm.latent"})
    references = {"cov": A.obs[["source_row", "ct"]], "emb": A.obsm["latent"]}
    called = graph_datasets(adata, by=[["obs", "sample"]], split_key=["obs", "split"], node_attrs=references)
    for g, h, i in zip(out["train"], direct, called["train"], strict=True):
        assert torch.equal(g.cov, h.cov) and torch.equal(g.emb, h.emb)
        assert torch.equal(i.cov, h.cov) and torch.equal(i.emb, h.emb)
    assert out["train"][0].cov.shape[1] == 4  # source_row, then ct's 3 categories


def test_no_test_split_gives_none(adata):
    adata = adata[adata.obs["split"] != "test"].copy()
    out = graph_datasets(adata, by=[["obs", "sample"]], split_key=["obs", "split"])
    assert out["test"] is None and len(out["train"]) == 3 and len(out["val"]) == 1


@pytest.mark.parametrize(
    ("param", "value", "match"),
    [
        ("x", ["obs", "ct"], "layers"),
        ("edges", ["obsm", "spatial"], "obsp"),
        ("by", [["layers", "log1p"]], "obs"),
        ("node_attrs", {"c": [["obs", "ct"], ["obsm", "latent"]]}, "obs columns only"),
        ("node_attrs", {"c": []}, "empty list"),
    ],
)
def test_fields_in_the_wrong_slot_are_refused_before_anything_runs(store, monkeypatch, param, value, match):
    params = {"by": [["obs", "sample"]], "split_key": ["obs", "split"], param: value}
    load = {"step": "anndata:load", "inputs": {"source": "source"}}
    with pytest.raises(PlanError, match=rf"step 2 \(geome:graph_datasets\): .*{match}"):
        Plan(
            {"source": InputPaths(store)},
            [load, {"step": "geome:graph_datasets", "inputs": {"adata": "adata"}, **params}],
        ).run()
