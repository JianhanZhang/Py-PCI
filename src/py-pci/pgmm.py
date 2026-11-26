'''Proximal outcome regression with generalized method of moments (GMM).'''
import numpy as np
from .base import BaseProximalOR

def construct_features(w, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), w, a, x))
    else:
        return np.column_stack((np.ones(len(a)), w, a))

def construct_instrument(z, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), z, a, x))
    else:
        return np.column_stack((np.ones(len(a)), z, a))

class ProximalGMM(BaseProximalOR):

    def __init__(self, treatment_type="binary", weighting_type="optimal", 
                 construct_features=construct_features, 
                 construct_instrument=construct_instrument):
        super().__init__(treatment_type=treatment_type)
        self.construct_features = construct_features
        self.construct_instrument = construct_instrument
        self.weighting_type = weighting_type

    def _new_unfitted(self):
        return ProximalGMM(
            treatment_type=self.treatment_type,
            weighting_type=self.weighting_type,
            construct_features=self.construct_features,
            construct_instrument=self.construct_instrument
        )

    def fit(self, y, a, z, w, x=None):
        D = self.construct_features(w=w, a=a, x=x)
        Z = self.construct_instrument(z=z, a=a, x=x)
        omega = self._weighting_matrix(Z=Z, D=D, y=y)
        theta_hat = np.linalg.solve(D.T @ Z @ omega @ Z.T @ D, D.T @ Z @ omega @ Z.T @ y)
        self.theta_hat = theta_hat
        self.w = w
        self.x = x
        self.z = z
        self.y = y
        self.a = a
        self.is_fitted = True

    def predict_bridge(self, w, a, x=None):
        self._check_is_fitted()

        D_new = self.construct_features(w=w, a=a, x=x)
        return D_new @ self.theta_hat

    def _moment_conditions(self, D, Z, y, theta):
        residuals = y - D @ theta
        moments = Z * residuals[:, None]
        return moments

    def _weighting_matrix(self, Z, D, y):
        n, q = Z.shape

        if self.weighting_type == "identity":
            return np.eye(q)

        elif self.weighting_type == "2sls":
            return np.linalg.solve(Z.T @ Z / n, np.eye(q))

        elif self.weighting_type == "optimal":
            theta_temp = np.linalg.solve(D.T @ Z @ Z.T @ D, D.T @ Z @ Z.T @ y)
            moments = self._moment_conditions(D=D, Z=Z, y=y, theta=theta_temp)
            S = moments.T @ moments / n
            return np.linalg.solve(S, np.eye(q))