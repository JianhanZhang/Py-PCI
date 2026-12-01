.. Py-PCI documentation master file, created by
   sphinx-quickstart on Mon Nov 30 21:28:32 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Py-PCI Documentation
====================

Py-PCI is a Python package for proximal causal inference.

The package provides flexible and reusable tools for causal effect
estimation and statistical inference in the presence of unmeasured
confounding under appropriate identification assumptions.

Main Features
-------------

* Proximal two-stage least squares (P2SLS).
* Proximal generalized method of moments (GMM).
* Multiple GMM weighting matrix options.
* User-defined outcome bridge and instrument functions.
* Binary, polytomous, and continuous treatments.
* Multiple negative control exposures and outcomes.
* Bootstrap-based statistical inference.
* High-level workflow pipelines for average treatment effects
  and potential outcome means.

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   demos

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api

.. toctree::
   :maxdepth: 1
   :caption: Additional Information

   references

Source Code
-----------

The source code is available on
`GitHub <https://github.com/JianhanZhang/Py-PCI>`_.

Indices and Tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

