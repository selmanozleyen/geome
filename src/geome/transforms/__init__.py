import warnings

from .add_adj_matrix import AddAdjMatrix
from .add_design_matrix import AddDesignMatrix
from .add_edge_index import AddEdgeIndex, AddEdgeIndexFromAdj
from .base.transform import Transform
from .categorize import Categorize
from .compose import Compose
from .one_hot_encode import SaveOneHotEncodeLabels
from .subset import Subset

__all__ = [
    "Transform",
    "AddAdjMatrix",
    "AddDesignMatrix",
    "Categorize",
    "Compose",
    "AddEdgeIndex",
    "AddEdgeIndexFromAdj",
    "Subset",
    "SaveOneHotEncodeLabels",
]

warnings.warn(
    "geome.transforms is deprecated and will be removed: build graphs with geome.GraphDataset from an AnnData whose "
    "obsp already holds them (e.g. squidpy's spatial_neighbors_radius with library_key=...).",
    FutureWarning,
    stacklevel=2,
)
