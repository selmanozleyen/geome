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

-   Basic tool, preprocessing and plotting functions
