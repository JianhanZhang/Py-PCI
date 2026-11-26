'''Base class of proximal outcome regression methods.'''
from abc import ABC, abstractmethod
import numpy as np
from .utils import bootstrap_ci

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
    def _new_unfitted(self):
        pass

    @abstractmethod
    def fit(self, y, a, z, w, x=None):
        pass

    @abstractmethod
    def predict_bridge(self, w, a, x=None):
        pass

    # Causal estimation
    def estimate_mean(self, a_list):
        self._check_is_fitted()

        means = np.zeros(len(a_list))
        for i in range(len(a_list)):
            a = np.full(len(self.w), a_list[i])
            means[i] = np.mean(self.predict_bridge(w=self.w, a=a, x=self.x))

        return means

    def estimate_ate(self, a1_list, a0_list):
        self._check_is_fitted()
        if len(a0_list) != len(a1_list):
            raise ValueError("a0_list and a1_list must have the same length.")
        return self.estimate_mean(a1_list) - self.estimate_mean(a0_list)

    # Bootstrap-based inference
    def bootstrap_models(self, n_bootstrap=500, random_state=None):
        self._check_is_fitted()
        if n_bootstrap < 2:
            raise ValueError("n_bootstrap must be at least 2.")

        rng = np.random.default_rng(random_state)
        n = len(self.y)

        bootstrap_models = []
        for b in range(n_bootstrap):
            # Bootstrap the indices
            indices = rng.choice(n, size=n, replace=True)

            # Construct the bootstrap dataset
            y_b = self.y[indices]
            a_b = self.a[indices]
            z_b = self.z[indices]
            w_b = self.w[indices]
            x_b = (self.x[indices] if self.x is not None else None)

            # Fit a new model using the bootstrap dataset
            model_b = self._new_unfitted()
            model_b.fit(y=y_b, a=a_b, z=z_b, w=w_b, x=x_b)

            # Add the fitted model to the list of all bootstrap models
            bootstrap_models.append(model_b)
        return bootstrap_models

    def _bootstrap_means(self, a_list, n_bootstrap, bootstrap_models=None, random_state=None):
        self._check_is_fitted()
        if bootstrap_models is not None:
            if n_bootstrap != len(bootstrap_models):
                raise ValueError("Number of models in bootstrap_models must equal n_bootstrap.")
            elif n_bootstrap < 2:
                raise ValueError("Number of models in bootstrap_models must be at least 2.")
        else:
            bootstrap_models = self.bootstrap_models(n_bootstrap=n_bootstrap, random_state=random_state)

        # Compute the mean for every bootstrap model
        bootstrap_means = np.zeros((len(a_list), n_bootstrap))
        for i, model_b in enumerate(bootstrap_models):
            bootstrap_means[:, i] = model_b.estimate_mean(a_list=a_list)

        return bootstrap_means

    def _bootstrap_ates(self, a0_list, a1_list, n_bootstrap, bootstrap_models=None, random_state=None):
        self._check_is_fitted()

        if len(a0_list) != len(a1_list):
            raise ValueError("a0_list and a1_list must have the same length.")
        elif n_bootstrap < 2:
            raise ValueError("Number of models in bootstrap_models must be at least 2.")

        if bootstrap_models is not None:
            if n_bootstrap != len(bootstrap_models):
                raise ValueError("Number of models in bootstrap_models must equal n_bootstrap.")
        else:
            bootstrap_models = self.bootstrap_models(n_bootstrap=n_bootstrap, random_state=random_state)

        # Compute the ATE for every bootstrap model
        bootstrap_ates = np.zeros((len(a0_list), n_bootstrap))
        for i, model_b in enumerate(bootstrap_models):
            bootstrap_ates[:, i] = model_b.estimate_ate(a0_list=a0_list, a1_list=a1_list)

        return bootstrap_ates

    def bootstrap_variance_for_mean(self, a_list, n_bootstrap, bootstrap_models=None, random_state=None):
        bootstrap_means = self._bootstrap_means(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.var(bootstrap_means, ddof=1, axis=1)

    def bootstrap_variance_for_ate(self, a0_list, a1_list, n_bootstrap, bootstrap_models=None, random_state=None):
        bootstrap_ates = self._bootstrap_ates(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.var(bootstrap_ates, ddof=1, axis=1)

    def bootstrap_std_for_mean(self, a_list, n_bootstrap, bootstrap_models=None, random_state=None):
        bootstrap_means = self._bootstrap_means(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.std(bootstrap_means, ddof=1, axis=1)

    def bootstrap_std_for_ate(self, a0_list, a1_list, n_bootstrap, bootstrap_models=None, random_state=None):
        bootstrap_ates = self._bootstrap_ates(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.std(bootstrap_ates, ddof=1, axis=1)

    def bootstrap_ci_for_mean(self, a_list, n_bootstrap, confidence_level=0.95, method="percentile", point_estimates=None, bootstrap_models=None, random_state=None):
        bootstrap_means = self._bootstrap_means(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        if point_estimates is None and method == "normal":
            point_estimates = self.estimate_mean(a_list=a_list)
        return bootstrap_ci(bootstrap_estimates=bootstrap_means, point_estimates=point_estimates, confidence_level=confidence_level, method=method)

    def bootstrap_ci_for_ate(self, a0_list, a1_list, n_bootstrap, confidence_level=0.95, method="percentile", point_estimates=None, bootstrap_models=None, random_state=None):
        bootstrap_ates = self._bootstrap_ates(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        if point_estimates is None and method == "normal":
            point_estimates = self.estimate_ate(a0_list=a0_list, a1_list=a1_list)
        return bootstrap_ci(bootstrap_estimates=bootstrap_ates, point_estimates=point_estimates, confidence_level=confidence_level, method=method)
