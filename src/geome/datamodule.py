"""A Lightning DataModule over PyG datasets: batching, a per-epoch train shuffle and a prefetch thread."""

from __future__ import annotations

from collections.abc import Iterator

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import Sampler
from torch_geometric.loader import DataLoader

from ._prefetch import Prefetch


class _EpochSampler(Sampler):
    """Indices ``0..n-1`` in order, or shuffled by ``(seed, epoch)``.

    Lightning calls ``loader.sampler.set_epoch(epoch)`` before every epoch (the hook DDP's
    ``DistributedSampler`` uses), and before the loader forks any workers.
    """

    def __init__(self, n: int, shuffle: bool, seed: int):
        self.n, self.shuffle, self.seed, self.epoch = n, shuffle, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n

    def __iter__(self) -> Iterator[int]:
        order = (
            np.random.default_rng([self.seed, self.epoch]).permutation(self.n) if self.shuffle else np.arange(self.n)
        )
        return iter(order.tolist())


class GraphDataModule(pl.LightningDataModule):
    """Loaders over PyG datasets, one per split, each given as a dataset.

    Parameters
    ----------
    train, val, test, predict
        PyG datasets, e.g. :class:`~geome.GraphDataset` s of one partition. Only train is shuffled.
    batch_size
        Graphs per batch.
    seed
        Seeds the per-epoch shuffle of train. The epoch comes from the trainer; without Lightning, call
        :meth:`set_epoch`.
    prefetch
        Batches loaded ahead on a background thread when ``num_workers == 0``; 0 disables it. Not used when
        the trainer runs more than one process: Lightning gives each a share of the data only through a
        DataLoader's sampler.
    num_workers
        DataLoader worker processes; the default 0 uses the prefetch thread instead, which is faster
        for zarr-backed datasets.
    pin_memory
        ``"auto"`` pins batches when CUDA is available.
    """

    def __init__(
        self,
        train=None,
        val=None,
        test=None,
        predict=None,
        *,
        batch_size: int = 1,
        seed: int = 0,
        prefetch: int = 2,
        num_workers: int = 0,
        pin_memory: bool | str = "auto",
    ):
        super().__init__()
        self.datasets = {
            name: ds
            for name, ds in {"train": train, "val": val, "test": test, "predict": predict}.items()
            if ds is not None
        }
        if not self.datasets:
            raise ValueError("pass at least one dataset.")
        for attr in ("var_names", "class_names", "node_attr_names"):
            values = {
                name: getattr(ds, attr) for name, ds in self.datasets.items() if getattr(ds, attr, None) is not None
            }
            first = next(iter(values.items()), None)
            for name, value in values.items():
                same = value == first[1] if isinstance(value, dict) else np.array_equal(value, first[1])
                if not same:
                    raise ValueError(f"{name} and {first[0]} datasets have different {attr}.")
        self._samplers = {name: _EpochSampler(len(ds), name == "train", seed) for name, ds in self.datasets.items()}
        self.batch_size, self.prefetch, self.num_workers = batch_size, prefetch, num_workers
        self.pin_memory = torch.cuda.is_available() if pin_memory == "auto" else bool(pin_memory)

    def set_epoch(self, epoch: int) -> None:
        """The epoch for the train shuffle; Lightning sets it, so this is for other loops."""
        for sampler in self._samplers.values():
            sampler.set_epoch(epoch)

    def _loader(self, name: str):
        if name not in self.datasets:
            raise RuntimeError(f"no {name} dataset was given.")
        loader = DataLoader(
            self.datasets[name],
            batch_size=self.batch_size,
            sampler=self._samplers[name],
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        distributed = self.trainer is not None and self.trainer.world_size > 1
        return (
            Prefetch(loader, self.prefetch) if self.num_workers == 0 and self.prefetch and not distributed else loader
        )

    def train_dataloader(self):
        """Train batches, shuffled per ``(seed, epoch)``."""
        return self._loader("train")

    def val_dataloader(self):
        """Validation batches, in order."""
        return self._loader("val")

    def test_dataloader(self):
        """Test batches, in order."""
        return self._loader("test")

    def predict_dataloader(self):
        """Prediction batches, in order."""
        return self._loader("predict")
