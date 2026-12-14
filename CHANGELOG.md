# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Fixed

-   One-hot labels had a different width, and their columns a different meaning, per graph: `ToCategoryIterator` now
    restores the input AnnData's categories on every sub-AnnData (see `preserve_categories` below).
-   `ToCategoryIterator` no longer yields empty AnnData objects for unused categories, and iterates a backed AnnData
    (each subset is loaded into memory on its own).
-   An `edge_index` computed on a larger AnnData (`AddEdgeIndex` in `preprocess` instead of `transform`) raises a
    `ValueError` instead of producing edges to nodes outside the graph.

### Changed

-   `Ann2Data.__call__` yields the graphs one at a time, as documented and as the notebooks use it, instead of
    returning a `(graphs, extras)` tuple; `to_list` collects them. The `save_subadata`, `save_data` and
    `save_preprocessed` flags are removed: run `preprocess`, the iterable and `transform` yourself to keep those.
-   `ToCategoryIterator(preserve_categories=...)` defaults to `True` (every categorical column of obs and var) and
    takes `True`, `False` or a list of columns; it was an empty list, which restored nothing.
-   The docs notebooks use `lightning.pytorch`; `pytorch_lightning`, `torch_sparse`, `torch_cluster`, `torch_scatter`
    and `session-info` are no longer dependencies (geome imports none of them).

### Added

-   `GraphDataset(source, by=, x=, y=, node_attrs=, split=, split_key=, edges=)`: one PyG graph per value of the `by`
    columns of `obs`, from an AnnData (in memory, backed or lazy) or a zarr store (a path, a `zarr.Group` or any
    zarr store) whose rows are sorted by `by`. Every field (`by`, `x`, `y`, `node_attrs`, `split_key`, `edges`) is an
    `anndata.acc` reference (`A.X`, `A.layers["k"]`, `A.obsm["k"]`, `A.obsp["k"]`, `A.obs["c"]`) or its dotted
    string; `by`, `y`, `split_key` and `edges` also take a bare column or key name. `x` must be X or a layer.
    A `node_attrs` entry is X, a layer or an obsm entry, or obs columns (one, or a list such as
    `A.obs[["age", "dose"]]`) stacked in that order as float32 columns. A numeric column is one column; any other
    column is one-hot over all of its categories. A list holds obs columns only, and `node_attr_names` names the
    columns. The names a graph has already (`x`, `y`, `edge_index`, `row`, `batch`, `ptr`) are refused.
    Graphs carry `x`, `edge_index` (from `edges`, sparse or dense), `row` (the cells' row positions in
    `source`), a one-hot `y` over all of the column's categories, and the `node_attrs`, all copies of the
    source's data. From a store, a batch of graphs is read in one zarr selection per array, through the zarrs
    codec pipeline, with the zarr settings in effect when the dataset is made (e.g. `zarr.config.set` of
    `codec_pipeline.file_handle_cache_size` around it). A `split` no graph has raises, and so does a graph cell without a value in `y` or in a
    `node_attrs` obs column (a missing category or a NaN).
-   `GraphDataModule(train=, val=, test=, predict=, batch_size=, seed=, prefetch=, num_workers=, pin_memory=)`:
    train shuffled by `(seed, epoch)`, batches loaded on a prefetch thread (not when the trainer runs several
    processes, which share the data out through a DataLoader's sampler). Per-graph randomness such as masking
    belongs in the model, e.g. `LightningModule.on_after_batch_transfer`, on the device. Datasets with different
    `var_names`, `class_names` or `node_attr_names` are refused. `graph_rows(obs, by)` gives each graph's rows.
-   Basic tool, preprocessing and plotting functions

### Deprecated

-   `geome.ann2data`, `geome.iterables` and `geome.transforms` warn with a `FutureWarning` on import and will be
    removed, with `geome.utils`, which only they use: put the graphs in `obsp` (e.g. squidpy's
    `spatial_neighbors_radius` with `library_key=`) and use `GraphDataset`. `import geome` no longer imports them.
