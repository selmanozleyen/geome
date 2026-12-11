"""Batched reads of several row ranges of a zarr array in one selection (from anndata-ooc, not on PyPI).

``read_runs`` uses zarr internals (``BasicIndexer``, ``Array._chunk_grid``, ``AsyncArray._get_selection``),
which is why zarr is pinned to the tested series.
"""

from __future__ import annotations

import asyncio

import numpy as np
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.core.indexing import BasicIndexer, Indexer


def runs(lo: np.ndarray, hi: np.ndarray) -> list[tuple[int, int]]:
    """Non-empty ``[lo, hi)`` ranges, with touching ones merged."""
    if not len(lo):
        return []
    first = np.flatnonzero(np.r_[True, lo[1:] != hi[:-1]])
    last = np.r_[first[1:] - 1, len(lo) - 1]
    return [(int(a), int(b)) for a, b in zip(lo[first], hi[last], strict=True) if b > a]


class _Runs(Indexer):
    """Several slices along ``axis`` read back to back as one selection (annbatch's ``MultiBasicIndexer``)."""

    def __init__(self, array: zarr.Array, runs: list[tuple[int, int]], axis: int):
        self.axis, self.drop_axes = axis, ()
        self.indexers = []
        for lo, hi in runs:
            selection = [slice(None)] * array.ndim
            selection[axis] = slice(lo, hi)
            self.indexers.append(BasicIndexer(tuple(selection), shape=array.shape, chunk_grid=array._chunk_grid))
        shape = list(array.shape)
        shape[axis] = sum(hi - lo for lo, hi in runs)
        self.shape = tuple(shape)

    def __iter__(self):
        offset = 0
        for indexer in self.indexers:
            for projection in indexer:
                out = list(projection.out_selection)
                out[self.axis] = slice(offset + out[self.axis].start, offset + out[self.axis].stop)
                yield projection._replace(out_selection=tuple(out))
            offset += indexer.shape[self.axis]


async def gather(coroutines: list) -> list:
    """Await ``coroutines`` together; call through ``zarr.core.sync.sync`` so they run on zarr's event loop."""
    return await asyncio.gather(*coroutines)


async def read_runs(array: zarr.Array, runs: list[tuple[int, int]], axis: int) -> np.ndarray:
    """``array``'s ``runs`` along ``axis``, concatenated, in one selection."""
    indexer = _Runs(array, runs, axis)
    out = np.empty(indexer.shape, dtype=array.dtype)
    if runs:
        prototype = default_buffer_prototype()
        await array._async_array._get_selection(indexer, prototype=prototype, out=prototype.nd_buffer(out))
    return out


class ZarrCSR:
    """A zarr CSR matrix: ``indptr`` held in memory, ``data``/``indices`` read as slice runs."""

    def __init__(self, group: zarr.Group):
        self.data, self.indices = group["data"], group["indices"]
        self.indptr = group["indptr"][:]
        self.width = int(group.attrs["shape"][1])
