import anndata as ad
import numpy as np
import pandas as pd

from geome import transforms


def test_categorize():
    adata = ad.AnnData(np.random.rand(50, 2), obs={"cell_type": ["a"] * 25 + ["b"] * 25})
    assert not isinstance(adata.obs["cell_type"].dtype, pd.CategoricalDtype)  # object or (pandas >= 3) str
    adata = transforms.Categorize(keys="cell_type")(adata)
    # has dtype('category')
    assert adata.obs["cell_type"].dtype == "category"
    # check if it does fail when called again
    adata = transforms.Categorize(keys="cell_type")(adata)


def test_categorize_list_arg():
    adata = ad.AnnData(np.random.rand(50, 2), obs={"cell_type": ["a"] * 25 + ["b"] * 25, "image_id": list("cd" * 25)})
    assert not isinstance(adata.obs["cell_type"].dtype, pd.CategoricalDtype)  # object or (pandas >= 3) str
    assert not isinstance(adata.obs["image_id"].dtype, pd.CategoricalDtype)
    adata = transforms.Categorize(keys=["cell_type", "image_id"])(adata)
    # has dtype('category')
    assert adata.obs["cell_type"].dtype == "category"
    assert adata.obs["image_id"].dtype == "category"
    # check if it does fail when called again
    adata = transforms.Categorize(keys=["cell_type", "image_id"])(adata)
