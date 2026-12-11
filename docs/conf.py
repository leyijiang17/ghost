"""Sphinx configuration for GHOST."""

import shutil
from importlib import metadata
from pathlib import Path

here = Path(__file__).parent

# The example notebooks live in ../examples; copy them next to the sources.
for notebook in (here.parent / "examples").glob("*.ipynb"):
    shutil.copy(notebook, here / "examples" / notebook.name)

project = "GHOST"
author = "Harrington, Jamneshan, Jiang, Keller-Ressel, Maggs and Wiesmann"
copyright = f"2026, {author}"
release = metadata.version("ghost-ot")

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "myst_nb",
]
exclude_patterns = ["_build"]

myst_enable_extensions = ["dollarmath", "amsmath"]
nb_execution_mode = "off"  # the notebooks are committed with their outputs

autodoc_member_order = "bysource"
autodoc_typehints_format = "short"
python_use_unqualified_type_names = True
autodoc_default_options = {"members": True, "undoc-members": True}
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

html_theme = "furo"
html_title = "GHOST"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
