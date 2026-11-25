'''The proximal 2-stage least squares (2SLS) method.'''
from .base import BaseProximalOR

class Proximal2SLS(BaseProximalOR):

    def fit(self, y, a, z, w, x=None):
        ...

    def predict_bridge(self, w, a, x=None):
        ...

    def _moment_conditions(self):
        ...

    def _moment_jacobian(self):
        ...

    def _weighting_matrix(self):
        ...
