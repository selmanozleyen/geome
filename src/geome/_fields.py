"""A field in any of three spellings: an ``anndata.acc`` accessor, its ``.`` string, or its ``/`` store path.

The same helpers as anndata-ooc's, which is not on PyPI.
"""

from __future__ import annotations

import re

from anndata.acc import A, AdRef, GraphAcc, LayerAcc, MultiAcc

SLOTS = ("X", "layers", "obs", "obsm", "obsp", "var", "varm", "varp", "uns")

Field = AdRef | LayerAcc | MultiAcc | GraphAcc | str
"""An accessor, a ``.`` string or a ``/`` path."""


def as_acc(field: Field) -> AdRef | LayerAcc | MultiAcc | GraphAcc:
    """The accessor for ``field``, whichever of the three spellings it uses."""
    if not isinstance(field, str):
        return field
    if "/" in field:
        return A.from_json([None if part == "" else part for part in field.split("/", 1)])
    return A.X if field == "X" else A.resolve(field)


def to_path(field: Field) -> str:
    """The ``/`` storage path of ``field``.

    One of ``"X"``, ``"layers/<k>"``, ``"obsm/<k>"``, ``"obsp/<k>"`` or ``"obs/<col>"``.
    """
    parts = A.to_json(as_acc(field))
    if parts[:2] == ["layers", None]:
        return "X"
    if len(parts) != 2:
        raise ValueError(f"{field!r} refers to part of an array ({parts}); a whole array or obs column is needed.")
    return "/".join(map(str, parts))


def obs_column(field: Field) -> str:
    """An ``obs`` column name from a bare name, ``A.obs["c"]``, ``"obs.c"`` or ``"obs/c"``."""
    if isinstance(field, str) and re.split(r"[./]", field, maxsplit=1)[0] not in SLOTS:
        return field  # a bare name, which may contain dots ("leiden.0.5")
    path = to_path(field)
    if not path.startswith("obs/"):
        raise ValueError(f"expected an obs column, got {field!r}")
    return path.split("/", 1)[1]
