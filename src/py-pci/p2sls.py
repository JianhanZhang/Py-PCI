'''The proximal 2-stage least squares (2SLS) method.'''
import numpy as np
from .base import BaseProximalOR

def construct_features_stage2(w, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), w, a, x))
    else:
        return np.column_stack((np.ones(len(a)), w, a))

def construct_features_stage1(z, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), z, a, x))
    else:
        return np.column_stack((np.ones(len(a)), z, a))

class Proximal2SLS(BaseProximalOR):

    def __init__(self, treatment_type="binary", 
                 construct_features_stage1=construct_features_stage1, 
                 construct_features_stage2=construct_features_stage2):
        super().__init__(treatment_type=treatment_type)
        self.construct_features_stage1 = construct_features_stage1
        self.construct_features_stage2 = construct_features_stage2

    def _new_unfitted(self):
        return Proximal2SLS(
            treatment_type=self.treatment_type,
            construct_features_stage1=self.construct_features_stage1,
            construct_features_stage2=self.construct_features_stage2
        )

    def fit(self, y, a, z, w, x=None):
        Z = self.construct_features_stage1(z=z, a=a, x=x)
        D = self.construct_features_stage2(w=w, a=a, x=x)

        # Stage 1
        beta_hat = np.linalg.lstsq(Z, D, rcond=None)[0]
        D_hat = Z @ beta_hat

        # Stage 2
        theta_hat = np.linalg.lstsq(D_hat, y, rcond=None)[0]

        self.theta_hat = theta_hat
        self.w = w
        self.x = x
        self.z = z
        self.y = y
        self.a = a
        self.is_fitted = True

    def predict_bridge(self, w, a, x=None):
        D_new = self.construct_features_stage2(w=w, a=a, x=x)
        return D_new @ self.theta_hat
