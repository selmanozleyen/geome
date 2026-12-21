import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import squidpy as sq

BY = ["split", "sample"]


@pytest.fixture
def adata():
    """5 samples x 12 cells, split 3/1/1 by sample, rows shuffled, with a neighbour graph built per graph."""
    rng = np.random.default_rng(0)
    samples, n_per = ["s1", "s2", "s3", "s4", "s5"], 12
    n = n_per * len(samples)
    x = rng.poisson(1.0, size=(n, 6)).astype(np.float32)
    adata = ad.AnnData(X=sp.csr_matrix(x))
    adata.var_names = [f"g{i}" for i in range(6)]
    adata.layers["log1p"] = sp.csr_matrix(np.log1p(x))
    adata.obsm["spatial"] = rng.uniform(0, 100, size=(n, 2))
    adata.obsm["latent"] = rng.normal(size=(n, 3)).astype(np.float32)
    adata.obs["sample"] = pd.Categorical(np.repeat(samples, n_per))
    adata = adata[rng.permutation(n)].copy()
    split = {"s1": "train", "s2": "train", "s3": "train", "s4": "val", "s5": "test"}
    adata.obs["split"] = pd.Categorical(adata.obs["sample"].map(split).astype(str))
    adata.obs["ct"] = pd.Categorical(rng.choice(["A", "B", "C"], size=n))
    adata.obs["source_row"] = np.arange(n)  # a column such a store may carry; GraphDataset's ``row`` ignores it
    adata.obs["graph"] = pd.Categorical(adata.obs["split"].astype(str) + "/" + adata.obs["sample"].astype(str))
    sq.gr.spatial_neighbors(adata, library_key="graph", n_neighs=4, coord_type="generic")
    return adata


@pytest.fixture
def store(adata, tmp_path):
    """``adata`` as a zarr store ordered so that every graph is one run of rows."""
    order = adata.obs.sort_values(BY, kind="stable").index
    adata[order].copy().write_zarr(tmp_path / "o.zarr")
    return tmp_path / "o.zarr"
