"""Several row ranges of a zarr array read in one selection: a copy of annbatch's code.

TODO(https://github.com/theislab/geome/issues/75): remove once zarr can express several range selections on one
axis (https://github.com/zarr-developers/zarr-python/issues/4438). It uses zarr internals, hence geome's zarr pin.

Copied from scverse/annbatch@cf3cc36e1677c6922b7fa906b2fb1d321ddc8280 (MIT License, Copyright (c) 2025, Ilan Gold):
``CSRContainer`` and ``MultiBasicIndexer`` from ``src/annbatch/utils.py``; ``zarr_version``, ``CSRDatasetElems`` and
the ``Loader`` methods ``_fetch_data_dense`` and ``_fetch_data_sparse`` from ``src/annbatch/loader.py``, as functions
(without ``self`` and ``@_fetch_data.register``). Keep it in step with annbatch.
The row offsets in ``MultiBasicIndexer`` follow scverse/annbatch#326.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from importlib.metadata import version
from typing import NamedTuple

import numpy as np
import zarr
from packaging.version import Version
from zarr import Array as ZarrArray

zarr_version = Version(version("zarr"))


@dataclass
class CSRContainer:
    """A low-cost container for moving around the buffers of a CSR object"""

    elems: tuple[np.ndarray, np.ndarray, np.ndarray]
    shape: tuple[int, int]
    dtype: np.dtype


# TODO: make this part of the public zarr or zarrs-python API.
# We can do chunk coalescing in zarrs based on integer arrays, so I think
# there would make sense with ezclump or similar.
# Another "solution" would be for zarrs to support integer indexing properly, if that pipeline works,
# or make this an "experimental setting" and to use integer indexing for the zarr-python pipeline.
# See: https://github.com/zarr-developers/zarr-python/issues/3175 for why this is better than simpler alternatives.
class MultiBasicIndexer(zarr.core.indexing.Indexer):
    """Custom indexer to enable joint fetching of disparate slices"""

    def __init__(self, indexers: list[zarr.core.indexing.Indexer]):
        self.shape = (sum(i.shape[0] for i in indexers), *indexers[0].shape[1:])
        self.drop_axes = indexers[0].drop_axes  # maybe?
        self.indexers = indexers

    def __iter__(self):
        row_offset = 0
        for indexer in self.indexers:
            for chunk in indexer:
                selection = chunk.out_selection
                rows = selection[0]
                shifted = slice(row_offset + rows.start, row_offset + rows.stop, rows.step)
                yield chunk._replace(out_selection=(shifted, *selection[1:]))
            # Chunks along other axes share output rows. Advance once per row range.
            row_offset += indexer.shape[0]


class CSRDatasetElems(NamedTuple):
    """Container for cached objects that will be indexed into to generate CSR matrices"""

    indptr: np.ndarray
    indices: zarr.AsyncArray
    data: zarr.AsyncArray


async def _fetch_data_dense(dataset: ZarrArray, rows: np.ndarray, out: np.ndarray) -> None:
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    row_runs = np.split(rows, breaks)
    indexer = MultiBasicIndexer(
        [
            zarr.core.indexing.BasicIndexer(
                (slice(int(r[0]), int(r[-1]) + 1), Ellipsis),
                shape=dataset.metadata.shape,
                chunk_grid=dataset.metadata.chunk_grid if zarr_version <= Version("3.1.6") else dataset._chunk_grid,
            )
            for r in row_runs
        ]
    )
    buffer_prototype = zarr.core.buffer.default_buffer_prototype()
    await dataset._async_array._get_selection(
        indexer,
        prototype=buffer_prototype,
        out=buffer_prototype.nd_buffer(out),
    )


async def _fetch_data_sparse(
    dataset: CSRDatasetElems,
    rows: np.ndarray,
    out: CSRContainer,
) -> None:
    # See https://github.com/scverse/anndata/blob/361325fc621887bf4f381e9412b150fcff599ff7/src/anndata/_core/sparse_dataset.py#L272-L295
    # for the inspiration of this function.
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    row_runs = np.split(rows, breaks)
    indptr, indices, data = dataset
    indptr_indices = [indptr[slice(s[0], s[-1] + 2)] for s in row_runs]
    indptr_limits = [slice(i[0].item(), i[-1].item()) for i in indptr_indices]
    indexer_data, indexer_indices = (
        MultiBasicIndexer(
            [
                zarr.core.indexing.BasicIndexer(
                    (l,),
                    shape=arr.metadata.shape,
                    chunk_grid=arr.metadata.chunk_grid if zarr_version <= Version("3.1.6") else arr._chunk_grid,
                )
                for l in indptr_limits
            ]
        )
        for arr in [data, indices]
    )

    buffer_prototype = zarr.core.buffer.default_buffer_prototype()
    await asyncio.gather(
        data._get_selection(
            indexer_data,
            prototype=buffer_prototype,
            out=buffer_prototype.nd_buffer(out.elems[0]),
        ),
        indices._get_selection(
            indexer_indices,
            prototype=buffer_prototype,
            out=buffer_prototype.nd_buffer(out.elems[1]),
        ),
    )
