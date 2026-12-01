"""Gpu Spatial Graph Pipeline."""

from importlib import import_module

from .datamodule import GraphDataModule, item_generator
from .dataset import GraphDataset, graph_rows

__all__ = ["GraphDataModule", "GraphDataset", "graph_rows", "item_generator"]

_DEPRECATED = {"ann2data", "iterables", "transforms"}


def __getattr__(name: str):
    """``geome.ann2data``, ``geome.iterables``, ``geome.transforms``: imported on first use, which warns."""
    if name in _DEPRECATED:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
