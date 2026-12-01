import warnings

from .base.abstract import Ann2DataAbstract
from .basic import Ann2DataBasic
from .by_category import Ann2DataByCategory

__all__ = [
    "Ann2DataBasic",
    "Ann2DataByCategory",
    "Ann2DataAbstract",
]

warnings.warn(
    "geome.ann2data is deprecated and will be removed: build graphs with geome.GraphDataset from an AnnData whose "
    "obsp already holds them (e.g. squidpy's spatial_neighbors_radius with library_key=...).",
    FutureWarning,
    stacklevel=2,
)
