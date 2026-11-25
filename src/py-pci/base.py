'''Base class of proximal outcome regression methods.'''
from abc import ABC, abstractmethod
import numpy as np

'''def construct_features(w, a, x=None):
    if x is not None:
        return np.column_stack((w, a, x))
    else:
        return np.column_stack((w, a))'''


class BaseProximalOR(ABC):

    def __init__(self, treatment_type="binary"):
        self.treatment_type = treatment_type
        self.is_fitted = False

    def _check_is_fitted(self):
        if not self.is_fitted:
            raise ValueError("The model is not fitted yet. Please call the 'fit' method first.")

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
        self._check_is_fitted()
        return np.mean(self.predict_bridge(w=self.w, a=a, x=self.x))

    def estimate_ate(self, a1=1, a0=0):
        self._check_is_fitted()
        return self.estimate_mean(a1) - self.estimate_mean(a0)

    # Sandwich-based inference
    def sandwich_variance(self):
        ...

    def sandwich_ci(self, confidence_level=0.95):
        ...

    # Bootstrap-based inference
    def bootstrap(self, n_bootstrap=500, random_state=None):
        ...

    def bootstrap_variance(self):
        ...

    def bootstrap_ci(self, confidence_level=0.95, method="percentile"):
        ...