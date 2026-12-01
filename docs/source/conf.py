"""Configuration file for the Sphinx documentation builder."""

from importlib.metadata import version as get_version

# Project information
project = "Py-PCI"
copyright = "2026, Jianhan Zhang"
author = "Jianhan Zhang"

release = get_version("py-pci")
version = release

# Sphinx extensions
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx"
]

# Docstring configuration
napoleon_numpy_docstring = True
napoleon_google_docstring = False

autoclass_content = "class"
autodoc_member_order = "bysource"

autosummary_generate = True

# External documentation
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None)
}

# General configuration
templates_path = ["_templates"]
exclude_patterns = []

# HTML configuration
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

html_theme_options = {
    "navigation_depth": 4,
    "collapse_navigation": False
}