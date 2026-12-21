import warnings

from .base.to_iterable import ToIterable
from .to_category_iterator import ToCategoryIterator

__all__ = [
    "ToIterable",
    "ToCategoryIterator",
]

warnings.warn(
    "geome.iterables is deprecated and will be removed: build graphs with geome.GraphDataset from an AnnData whose "
    "obsp already holds them (e.g. squidpy's spatial_neighbors_radius with library_key=...).",
    FutureWarning,
    stacklevel=2,
)
