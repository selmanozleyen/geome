import importlib
import subprocess
import sys

import pytest

DEPRECATED = ["geome.ann2data", "geome.iterables", "geome.transforms"]


def test_importing_geome_does_not_warn():
    """No geome warning on import, in a fresh interpreter; dependencies may warn (torch does)."""
    code = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import geome\n"
        "    geome.GraphDataset, geome.GraphDataModule\n"
        "print([str(w.message) for w in caught if 'geome' in str(w.message)])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


@pytest.mark.parametrize("name", DEPRECATED)
def test_the_ann2data_pipeline_is_deprecated(name, monkeypatch):
    for module in [m for m in sys.modules if m == name or m.startswith(f"{name}.")]:
        monkeypatch.delitem(sys.modules, module)  # imported again, so its warning runs again
    with pytest.warns(FutureWarning, match=rf"{name} is deprecated"):
        importlib.import_module(name)
