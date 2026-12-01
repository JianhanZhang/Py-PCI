Quickstart
==========

Py-PCI provides both individual proximal causal inference
estimators and high-level workflow pipelines.

Data Preparation
----------------

Suppose that we have the following NumPy arrays:

* ``y``: outcome, with shape ``(n_samples,)``.
* ``a``: treatment, with shape ``(n_samples,)``.
* ``z``: negative control exposures.
* ``w``: negative control outcomes.
* ``x``: observed covariates, or ``None`` if unavailable.

Negative control variables and observed covariates should be
represented as two-dimensional arrays.

Proximal Two-Stage Least Squares
--------------------------------

Initialize and fit the estimator:

.. code-block:: python

   from py_pci.p2sls import Proximal2SLS

   model = Proximal2SLS(treatment_type="binary")
   model.fit(y=y, a=a, z=z, w=w, x=x)

Estimate potential outcome means:

.. code-block:: python

   means = model.estimate_mean(a_list=[0, 1])

Estimate the average treatment effect:

.. code-block:: python

   ate = model.estimate_ate(a0_list=[0], a1_list=[1])

Construct a bootstrap confidence interval:

.. code-block:: python

   ci = model.bootstrap_ci_for_ate(
       a0_list=[0],
       a1_list=[1],
       n_bootstrap=500,
       confidence_level=0.95,
       method="percentile",
       random_state=607
   )

Proximal Generalized Method of Moments
-------------------------------------

.. code-block:: python

   from py_pci.pgmm import ProximalGMM

   model = ProximalGMM(
       treatment_type="binary",
       weighting_type="optimal"
   )

   model.fit(y=y, a=a, z=z, w=w, x=x)

   ate = model.estimate_ate(a0_list=[0], a1_list=[1])

Using Workflow Pipelines
------------------------

Multiple estimators can be compared using a single workflow
pipeline.

.. code-block:: python

   from py_pci.pipeline import run_ate_pipeline

   pci_methods = {
       "P2SLS": Proximal2SLS(),
       "PGMM": ProximalGMM(weighting_type="optimal")
   }

   results = run_ate_pipeline(
       a0_list=[0],
       a1_list=[1],
       pci_methods=pci_methods,
       outcome=y,
       treatment=a,
       nce=z,
       nco=w,
       covariates=x,
       n_bootstrap=500,
       random_state=607
   )

   print(results)

For additional examples, see the demonstration notebooks.

.. note::

   Causal interpretation requires appropriate proximal
   identification assumptions and suitable bridge and instrument
   specifications. Categorical treatments may require custom
   feature construction functions.