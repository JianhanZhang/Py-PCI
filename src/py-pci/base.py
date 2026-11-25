'''Base class of proximal outcome regression methods.'''
from abc import ABC, abstractmethod
import numpy as np


class BaseProximalOR(ABC):

    @abstractmethod
    def fit(self, y, a, z, w, x=None):
        pass

    @abstractmethod
    def predict_bridge(self, w, a, x=None):
        pass

    @abstractmethod
    def _moment_conditions(self):
        pass

    @abstractmethod
    def _moment_jacobian(self):
        pass

    @abstractmethod
    def _weighting_matrix(self):
        pass

    # Causal estimation
    def estimate_mean(self, a):
        ...

    def estimate_ate(self, a1=1, a0=0):
        ...

    # Sandwich-based inference
    def sandwich_variance(self):
        ...

    def sandwich_ci(self, confidence_level=0.95):
        ...

    # Bootstrap-based inference
    def bootstrap(self, n_bootstrap=500,
                  random_state=None):
        ...

    def bootstrap_variance(self):
        ...

    def bootstrap_ci(self, confidence_level=0.95,
                     method="percentile"):
        ...