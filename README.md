# Py-PCI: A Python Package for Proximal Causal Inference

Py-PCI is a Python package for proximal causal inference.

The package provides flexible and reusable proximal causal inference 
tools for causal effect estimation and statistical inference in the 
presence of unmeasured confounding under appropriate identification 
assumptions.

[Py-PCI Documentation](https://py-pci.readthedocs.io/en/latest/)

## Main Features

* Proximal two-stage least squares (P2SLS) [2].
* Proximal generalized method of moments (GMM) [1].
* Multiple GMM weighting matrix options.
* User-defined outcome bridge and instrument functions.
* Binary, polytomous, and continuous treatments.
* Multiple negative control exposures and outcomes.
* Bootstrap-based statistical inference.
* High-level workflow pipelines for average treatment effects
  and potential outcome means.

## Methods Implemented in Py-PCI

- **Two Stage Proximal least Squares [2]:** This method estimates an outcome confounding bridge function that is linear in its parameters through two least squares regressions. In the first stage, the bridge feature matrix $\phi(W,A,X)$ is regressed on the instrument feature matrix $\psi(Z,A,X)$. In the second stage, the observed outcome $Y$ is regressed on the fitted features from the first stage to estimate the bridge parameters. `Py-PCI` allows users to specify the bridge feature matrix $\phi(W,A,X)$ and the instrument feature matrix $\psi(Z,A,X)$. 

- **Proximal Generalized Method of Moments (GMM) [1]:** This method first estimates the outcome bridge function $h$ using GMM, with $h$ specified to be linear in its parameters. Then, the mean potential outcome is estimated as $\hat{E}[\hat{Y}(a)]=\hat{E}[\hat{h}(W,a,X)]$, and the average treatment effect is estimated as $\hat{E}[\hat{Y}(a_1)] - \hat{E}[\hat{Y}(a_0)]$. \texttt{Py-PCI} allows users to specify the bridge feature matrix $\phi(W,A,X)$ and the instrument feature matrix $\psi(Z,A,X)$, which are used in GMM. `Py-PCI` also allows users to choose from 3 options of GMM weighting matrices that differ in terms of optimality and computational cost.

## Modules

- `py_pci.base`: This module contains the `BaseProximalOR` class, which is the base class for all of the two PCI methods implemented. This class implements the estimation and inference functions, which are shared between the two PCI methods implemented.

- `py_pci.p2sls`: This module contains the `Proximal2SLS` class, which implements two stage proximal least squares and is a subclass of `BaseProximalOR`. It contains methods to fit the two least square regressions. It inherits the estimation and inference methods from the `BaseProximalOR`.

- `py_pci.pgmm`: This module contains the `ProximalGMM` class, which implements Proximal GMM and is a subclass of `BaseProximalOR`. It contains methods to fit the GMM. It inherits the estimation and inference methods from the `BaseProximalOR`.

- `py_pci.pipeline`: This module contains two pipeline functions, one for the mean potential outcome and the other for the average treatment effect. Each pipeline function takes in a dataset and returns the relevant point estimates, standard deviation, and confidence interval together.

## Installation

### Installation from PyPI

`Py-PCI` is not yet available on PyPI. We recommend installing the package directly from its GitHub repository.

### Installation from Source

`Py-PCI` can be installed directly from its GitHub repository.

First, clone the repository:

```bash
   git clone https://github.com/JianhanZhang/Py-PCI.git
   cd Py-PCI
```

Then install the package:

```bash
   python -m pip install ".[test,demo,docs]"
```

Alternatively, it is also valid to run:

```bash
    make install
```

Required dependencies will be installed alongside the `Py-PCI`.

### Development Installation

For users who wish to modify the source code, we recommend
installing the package in editable mode:

```bash
   python -m pip install -e ".[test,demo,docs]"
```

Alternatively, it is also valid to run:
```bash
    make dev
```

### Verify the Installation

The installation can be verified by importing the estimators:

```python
   from py_pci.p2sls import Proximal2SLS
   from py_pci.pgmm import ProximalGMM
```

## Testing

We provide a comprehensive test suite for `Py-PCI`. To run the test suite:

```bash
make test
```

## Demos

We provide two Jupyter Notebook-based demos for `Py-PCI`.

[Demo 1:](https://github.com/JianhanZhang/Py-PCI/blob/main/demos/simulation_demo.ipynb) This demo replicates the simulation study in [1] using `Py-PCI`.

[Demo 2:](https://github.com/JianhanZhang/Py-PCI/blob/main/demos/application_demo.ipynb) This demo uses `Py-PCI` to analyze a synthetic healthcare dataset.

To run the demos, first install `Py-PCI` following instructions in earlier sections. Then, launch Jupyter Notebook from the `demos/` directory:

```bash
cd demos
python -m notebook
```

Open the desired demo notebook and run all cells sequentially.

## References

[1] Miao, W., Shi, X., Li, Y., and Tchetgen Tchetgen, E. J.
   (2024). A confounding bridge approach for double negative
   control inference on causal effects.
   `arXiv:1808.04945 [https://arxiv.org/abs/1808.04945](https://arxiv.org/abs/1808.04945).

[2] Tchetgen Tchetgen, E. J., Ying, A., Cui, Y., Shi, X.,
   and Miao, W. (2024).
   An introduction to proximal causal inference.
   Statistical Science, 39(3), 375--390.
   `DOI: 10.1214/23-STS911
   [https://doi.org/10.1214/23-STS911](https://doi.org/10.1214/23-STS911).
