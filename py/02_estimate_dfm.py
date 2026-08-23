"""Deprecated command wrapper for one migration cycle.

Use ``02_estimate_static_pca.py``. The underlying model is a static PCA bridge,
not a dynamic factor model.
"""
from pathlib import Path
import runpy
import warnings

warnings.warn(
    "02_estimate_dfm.py is deprecated; running 02_estimate_static_pca.py",
    DeprecationWarning,
)
runpy.run_path(str(Path(__file__).with_name("02_estimate_static_pca.py")), run_name="__main__")
