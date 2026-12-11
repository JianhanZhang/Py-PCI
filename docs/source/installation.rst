Installation
============

Installation from PyPI
---------------------

Py-PCI is not yet available on PyPI. We recommend installing the package directly from its GitHub repository.

Installation from Source
------------------------

Py-PCI can be installed directly from its GitHub repository.

First, clone the repository:

.. code-block:: bash

   git clone https://github.com/JianhanZhang/Py-PCI.git
   cd Py-PCI

Then install the package:

.. code-block:: bash

   python -m pip install .

Alternatively, it is also valid to run:

.. code-block:: bash

   make install

Required dependencies will be installed alongside the `Py-PCI`.

Development Installation
------------------------

For users who wish to modify the source code, we recommend
installing the package in editable mode:

.. code-block:: bash

   python -m pip install -e .

Alternatively, it is also valid to run:

.. code-block:: bash

   make dev

Verify the Installation
-----------------------

The installation can be verified by importing the estimators:

.. code-block:: python

   from py_pci.p2sls import Proximal2SLS
   from py_pci.pgmm import ProximalGMM