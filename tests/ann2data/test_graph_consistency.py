"""Graphs from one AnnData agree on label columns, contain no empty graphs, and reject foreign edges."""

from types import GeneratorType

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from geome import ann2data, iterables, transforms


def _adata():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame(
        {
            "sample": pd.Categorical(["s1"] * 4 + ["s2"] * 4 + ["s3"] * 4, categories=["s1", "s2", "s3", "unused"]),
            # s2 has only "a", s3 only "c": per-sample one-hot widths would differ
            "cell_type": pd.Categorical(list("abca") + list("aaaa") + list("cccc"), categories=["a", "b", "c"]),
        },
        index=[f"cell{i}" for i in range(12)],
    )
    return ad.AnnData(rng.random((12, 3), dtype=np.float32), obs=obs, obsm={"spatial": rng.random((12, 2))})


def _a2d(**iterator_kwargs):
    return ann2data.Ann2DataBasic(
        fields={"x": ["X"], "y": ["obs/cell_type"], "edge_index": ["uns/edge_index"]},
        adata2iter=iterables.ToCategoryIterator("sample", **iterator_kwargs),
        transform=transforms.AddEdgeIndex(
            spatial_key="spatial", key_added="graph", edge_index_key="edge_index", func_args={"n_neighs": 2}
        ),
    )


def test_call_yields_the_graphs():
    a2d = _a2d()

    assert isinstance(a2d(_adata()), GeneratorType)
    assert len(a2d.to_list(_adata())) == 3


def test_iterates_a_backed_anndata(tmp_path):
    _adata().write_h5ad(tmp_path / "a.h5ad")
    backed = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")

    subsets = list(iterables.ToCategoryIterator("sample")(backed))

    assert [s.n_obs for s in subsets] == [4, 4, 4]
    assert not any(s.isbacked for s in subsets)


def test_one_hot_columns_are_the_same_classes_in_every_graph():
    for graph in _a2d()(_adata()):
        assert graph.y.shape[1] == 3  # a, b, c -- even where a sample has only one of them


@pytest.mark.parametrize("preserve", [True, ["cell_type"]])
def test_preserve_categories_takes_a_bool_or_a_list(preserve):
    assert {g.y.shape[1] for g in _a2d(preserve_categories=preserve)(_adata())} == {3}


def test_preserve_categories_false_keeps_each_subsets_own_categories():
    assert {g.y.shape[1] for g in _a2d(preserve_categories=False)(_adata())} == {1, 3}


def test_unused_categories_give_no_empty_graphs():
    assert [g.num_nodes for g in _a2d()(_adata())] == [4, 4, 4]


def test_edges_computed_on_the_whole_anndata_are_rejected():
    a2d = ann2data.Ann2DataBasic(
        fields={"x": ["X"], "edge_index": ["uns/edge_index"]},
        adata2iter=iterables.ToCategoryIterator("sample"),
        preprocess=transforms.AddEdgeIndex(
            spatial_key="spatial", key_added="graph", edge_index_key="edge_index", func_args={"n_neighs": 2}
        ),
    )

    with pytest.raises(ValueError, match="transform"):
        a2d.to_list(_adata())
