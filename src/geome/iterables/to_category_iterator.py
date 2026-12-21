from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from anndata import AnnData

from geome.utils import get_from_loc

from .base.to_iterable import ToIterable


@dataclass
class ToCategoryIterator(ToIterable):
    """Iterates over `adata` by category on the given axis (either obs(0) or var(1)).

    Args:
    ----
    category (str): The category to iterate over.
    axis (int | str): The axis along which to iterate over the categories. Can be either 0, 1, "obs" or "var".
        0 or "obs" means the categories are in the observation axis.
        1 or "var" means the categories are in the variable axis.
    preserve_categories (bool | list): Restore the categories the input AnnData has on each sub-AnnData, which
        otherwise drops the ones it does not contain (so a one-hot encoding of a column would get a different width,
        and its columns a different meaning, per graph). True (default) restores every categorical column of obs and
        var, a list restores those columns, False restores none.
    """

    category: str
    axis: Literal[0, 1, "obs", "var"] = "obs"
    preserve_categories: bool | list = True

    def __post_init__(self):
        if self.axis not in (0, 1, "obs", "var"):
            raise TypeError("axis needs to be one of obs, var, 0 or 1")
        if isinstance(self.axis, int):
            self.axis = ("obs", "var")[self.axis]

    def __call__(self, adata: AnnData) -> Iterator[AnnData]:
        """Iterates over `adata` by category on the given axis (either obs(0) or var(1)).

        Preserves the categories in the resulting AnnData obs and var Series if `preserve_categories` is True.
        Returns an iterator, which means it can be only iterated once per call.

        Args:
        ----
        adata (AnnData): AnnData object to iterate over.

        Yields
        ------
        adata[adata.axis[category] == cat] for each cat in adata.axis[category].categories
        """
        cats_df = get_from_loc(adata, f"{self.axis}/{self.category}")
        cats = cats_df.dtypes.categories
        preserved_categories = {"obs": {}, "var": {}}
        for axis in ("obs", "var"):
            frame = getattr(adata, axis)
            keys = frame.columns if self.preserve_categories is True else (self.preserve_categories or [])
            for key in keys:
                if key in frame.columns and frame[key].dtype.name == "category" and key != self.category:
                    preserved_categories[axis][key] = frame[key].cat.categories

        present = set(cats_df.dropna().unique())
        for cat in (c for c in cats if c in present):  # no empty graphs for unused categories
            subadata = adata[cats_df == cat]
            subadata = subadata.to_memory() if adata.isbacked else subadata.copy()  # backed: load only this subset
            # if categories are preserved
            if self.preserve_categories is not False:
                for axis in ("obs", "var"):
                    for key, val in preserved_categories[axis].items():
                        if key in getattr(subadata, axis):
                            subadata_axis = getattr(subadata, axis)
                            subadata_axis[key] = subadata_axis[key].cat.set_categories(val)
            yield subadata
