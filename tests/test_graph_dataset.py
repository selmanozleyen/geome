import threading
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
import torch
import zarr
from anndata.acc import A
from anndata.experimental import read_lazy
from lightning.fabric.utilities.data import _set_sampler_epoch
from torch_geometric.loader import DataLoader

from geome import GraphDataModule, GraphDataset, item_generator
from geome._prefetch import Prefetch

BY = ["split", "sample"]
KEYS = ("x", "edge_index", "y")


def _items(dataset):
    return [dataset[i] for i in range(len(dataset))]


def _assert_same(a_items, b_items, keys=KEYS):
    for a, b in zip(a_items, b_items, strict=True):
        for key in keys:
            assert torch.equal(a[key], b[key]), key


def test_any_source_gives_the_same_graphs(adata, store, tmp_path):
    ad.read_zarr(store).write_h5ad(tmp_path / "o.h5ad")
    sources = {
        "in memory, unordered": adata,
        "in memory, ordered": ad.read_zarr(store),
        "anndata read_lazy": read_lazy(zarr.open_group(store, mode="r")),
        "backed h5ad": ad.read_h5ad(tmp_path / "o.h5ad", backed="r"),
    }
    reference = _items(GraphDataset(store, by=BY, y="ct"))
    assert len(reference) == 5
    for source in sources.values():
        _assert_same(reference, _items(GraphDataset(source, by=BY, y="ct")))


@pytest.mark.parametrize("kind", ["path", "group", "fsspec store"])
def test_a_store_can_be_given_as_a_group_or_any_zarr_store(store, kind):
    source = {
        "path": store,
        "group": zarr.open_group(store, mode="r"),
        "fsspec store": zarr.storage.FsspecStore.from_url(f"file://{store}", read_only=True),
    }[kind]
    _assert_same(_items(GraphDataset(store, by=BY, y="ct")), _items(GraphDataset(source, by=BY, y="ct")))


@pytest.mark.parametrize("ordered", [False, True])
def test_row_is_the_cells_position_in_the_source(adata, store, ordered):
    source = ad.read_zarr(store) if ordered else adata
    for graph in _items(GraphDataset(store if ordered else adata, by=BY)):
        np.testing.assert_array_equal(graph.x.numpy(), source.X[graph.row.numpy()].toarray())


def _without_ct(adata):
    adata.obs.loc[adata.obs_names[0], "ct"] = None
    return adata


WRONG = {
    "no such edges": (lambda a: GraphDataset(a, by=BY, edges="missing"), KeyError, "spatial_neighbors"),
    "split not in by": (lambda a: GraphDataset(a, by="sample", split="train"), ValueError, "split needs 'split'"),
    "misspelled split": (lambda a: GraphDataset(a, by=BY, split="trian"), ValueError, r"no graph has split='trian'"),
    "x not X or a layer": (lambda a: GraphDataset(a, by=BY, x=A.obsm["latent"]), ValueError, "expected an layers"),
    "edges not obsp": (lambda a: GraphDataset(a, by=BY, edges=A.obsm["latent"]), ValueError, "expected an obsp"),
    "part of an array": (lambda a: GraphDataset(a, by=BY, x=A.X[:, "g0"]), ValueError, "a whole array is needed"),
    "y not an obs column": (lambda a: GraphDataset(a, by=BY, y=A.obsm["latent"]), ValueError, "expected an obs"),
    "cells without y": (lambda a: GraphDataset(_without_ct(a), by=BY, y="ct"), ValueError, "1 cells in the graphs"),
    "label_counts level": (
        lambda a: GraphDataset(a, by=BY, y="ct").label_counts("graphs"), ValueError, "level must be"
    ),
}  # fmt: skip


@pytest.mark.parametrize(("make", "error", "match"), WRONG.values(), ids=WRONG)
def test_dataset_checks_its_arguments(adata, make, error, match):
    with pytest.raises(error, match=match):
        make(adata)


def test_a_store_must_be_ordered_by_the_graphs(store):
    with pytest.raises(ValueError, match="not ordered by"):
        GraphDataset(store, by="ct")  # cell types are scattered over the store's rows
    assert len(GraphDataset(store, by=BY)) == 5 and len(GraphDataset(store, by=BY, split="train")) == 3


def test_graphs_never_share_memory_with_the_source(adata):
    adata.X = adata.X.toarray()
    adata.obsm["latent"] = np.ascontiguousarray(adata.obsm["latent"])
    graph = GraphDataset(adata[adata.obs.sort_values(BY).index].copy(), by=BY, extra={"emb": A.obsm["latent"]})
    before = graph.adata.X.copy(), graph.adata.obsm["latent"].copy()
    item = graph[0]
    item.x[:] = -1
    item.emb[:] = -1
    np.testing.assert_array_equal(graph.adata.X, before[0])
    np.testing.assert_array_equal(graph.adata.obsm["latent"], before[1])


def test_a_dense_graph_in_a_store_gives_the_same_edges(adata, tmp_path):
    ordered = adata[adata.obs.sort_values(BY, kind="stable").index].copy()
    ordered.obsp["spatial_connectivities"] = ordered.obsp["spatial_connectivities"].toarray()
    ordered.write_zarr(tmp_path / "dense.zarr")
    in_memory, stored = (GraphDataset(src, by=BY) for src in (ordered, tmp_path / "dense.zarr"))
    _assert_same(_items(in_memory), _items(stored), ("x", "edge_index"))


def test_every_spelling_gives_the_same_graphs(store):
    datasets = [
        GraphDataset(store, by=BY, x=A.layers["log1p"], y=A.obs["ct"], extra={"emb": A.obsm["latent"]}),
        GraphDataset(store, by=BY, x="layers.log1p", y="obs.ct", extra={"emb": "obsm.latent"}),
        GraphDataset(
            store,
            by=[A.obs["split"], "obs.sample"],
            x="layers.log1p",
            y="ct",
            extra={"emb": "obsm.latent"},
            edges=A.obsp["spatial_connectivities"],
        ),
        GraphDataset(
            store, by=BY, x="layers.log1p", y="ct", extra={"emb": "obsm.latent"}, edges="obsp.spatial_connectivities"
        ),
    ]
    items = [_items(d) for d in datasets]
    for other in items[1:]:
        _assert_same(items[0], other, (*KEYS, "emb"))
    assert np.asarray(items[0][0].emb).shape[1] == 3


def _datamodule(path, **kwargs):
    ds = {s: GraphDataset(path, by=BY, y="ct", split=s) for s in ("train", "val", "test")}
    return GraphDataModule(**ds, predict=GraphDataset(path, by=BY, y="ct"), **kwargs)


def test_datamodule_hands_idx_epoch_and_split_to_the_item_transform(store):
    seen = []

    def item_transform(data, *, idx, epoch, split):
        seen.append((split, epoch))
        data.noise = torch.rand(1, generator=item_generator(0, idx, epoch if split == "train" else None))
        return data

    dm = _datamodule(store, batch_size=2, item_transform=item_transform)
    val = [b.noise for b in dm.val_dataloader()]
    assert sum(b.num_graphs for b in dm.train_dataloader()) == 3
    assert sum(b.num_graphs for b in dm.predict_dataloader()) == 5
    loader = dm.train_dataloader()
    _set_sampler_epoch(loader, 3)  # what Lightning's fit loop does before every epoch
    list(loader)
    assert ("train", 3) in seen and {s for s, _ in seen} == {"train", "val", "predict"}
    assert [b.noise for b in dm.val_dataloader()][0].tolist() == val[0].tolist()


def test_train_shuffle_depends_on_seed_and_epoch_only(store):
    def order(epoch, seed=0):
        dm = _datamodule(store, seed=seed)
        dm.set_epoch(epoch)
        return [int(b.row[0]) for b in dm.train_dataloader()]

    assert order(0) == order(0) and order(5, seed=1) == order(5, seed=1)
    assert len({tuple(order(e)) for e in range(6)}) > 1


def test_datamodule_rejects_splits_with_different_genes(adata, store):
    other = adata.copy()
    other.var_names = [f"other{i}" for i in range(other.n_vars)]
    with pytest.raises(ValueError, match="var_names"):
        GraphDataModule(train=GraphDataset(store, by=BY, split="train"), val=GraphDataset(other, by=BY, split="val"))


def test_several_processes_get_a_dataloader_not_the_prefetch_thread(store):
    dm = _datamodule(store, batch_size=2)
    assert isinstance(dm.train_dataloader(), Prefetch)
    dm.trainer = SimpleNamespace(world_size=2)  # Lightning shares data out only through a DataLoader's sampler
    assert isinstance(dm.train_dataloader(), DataLoader)


def test_prefetch_releases_its_thread_on_early_exit_and_forwards_errors():
    before = threading.active_count()
    for _ in Prefetch(range(1000), depth=2):
        break
    assert threading.active_count() == before

    def broken():
        yield 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        list(Prefetch(broken()))


def test_a_batch_reads_the_same_graphs_as_one_at_a_time(store):
    """Batched store reads merge touching row ranges; any order and subset gives the in-memory path's graphs."""
    kwargs = {"by": BY, "y": "ct", "extra": {"emb": A.obsm["latent"]}}
    dataset = GraphDataset(store, **kwargs)
    single = _items(GraphDataset(ad.read_zarr(store), **kwargs))  # one slice per graph, no batching
    for indices in ([0, 1, 2, 3, 4], [4, 0, 2], [3], [1, 2]):
        _assert_same([single[i] for i in indices], dataset.__getitems__(indices), (*KEYS, "emb"))
    view = dataset[[3, 1]]  # a PyG view: positions map through its indices
    _assert_same([single[3], single[1]], view.__getitems__([0, 1]))


def test_a_backed_anndata_in_zarr_is_read_like_its_store(store):
    """X, a graph and an obsm array backed in zarr (as annchain-anndata's load and sort give them): batched reads
    through zarrs, the same graphs as from the store."""
    g, mem = zarr.open_group(store, mode="r"), ad.read_zarr(store)
    backed = ad.AnnData(
        X=ad.io.sparse_dataset(g["X"]),
        obs=mem.obs,
        var=mem.var,
        obsm={"latent": g["obsm/latent"]},
        obsp={"spatial_connectivities": ad.io.sparse_dataset(g["obsp/spatial_connectivities"])},
    )
    kwargs = {"by": BY, "y": "ct", "extra": {"emb": A.obsm["latent"]}}
    dataset = GraphDataset(backed, **kwargs)

    assert all(dataset._batched(key) for key in dataset._elements)
    for elem in dataset._elements.values():
        arrays = [elem] if isinstance(elem, zarr.Array) else [elem.data, elem.indices]
        assert all(type(a._async_array.codec_pipeline).__name__ == "ZarrsCodecPipeline" for a in arrays)
    single = _items(GraphDataset(store, **kwargs))
    _assert_same([single[i] for i in [4, 0, 2]], dataset.__getitems__([4, 0, 2]), (*KEYS, "emb"))


def test_store_arrays_are_read_through_zarrs(store):
    dataset = GraphDataset(store, by=BY, y="ct")

    for elem in dataset._elements.values():
        arrays = [elem] if isinstance(elem, zarr.Array) else [elem.data, elem.indices]
        assert all(type(a._async_array.codec_pipeline).__name__ == "ZarrsCodecPipeline" for a in arrays)
    assert type(zarr.open_group(store)["X/data"]._async_array.codec_pipeline).__name__ != "ZarrsCodecPipeline"
