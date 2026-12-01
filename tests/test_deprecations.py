import subprocess
import sys

import pytest


def _imports_cleanly(code: str) -> bool:
    """Whether ``code`` runs with FutureWarnings turned into errors, in a fresh interpreter (imports are cached)."""
    return (
        subprocess.run([sys.executable, "-W", "error::FutureWarning", "-c", code], capture_output=True).returncode == 0
    )


def test_importing_geome_does_not_warn():
    assert _imports_cleanly("import geome; geome.GraphDataset, geome.GraphDataModule")


@pytest.mark.parametrize(
    "code", ["import geome.ann2data", "from geome import iterables", "import geome; geome.transforms"]
)
def test_the_ann2data_pipeline_is_deprecated(code):
    assert not _imports_cleanly(code)
