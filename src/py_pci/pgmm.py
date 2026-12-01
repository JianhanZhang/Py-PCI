'''Proximal outcome regression with generalized method of moments (GMM).'''
import numpy as np
from .base import BaseProximalOR

def construct_features(w, a, x=None):
    """Construct the default additive bridge feature matrix.

    Stack an intercept, the negative control outcomes, treatment and optional
    covariates in that order. No categorical encoding or interaction terms
    are added automatically.

    Parameters
    ----------
    w : numpy.ndarray of shape (n_samples, n_proxies)
        Observed negative control outcomes.
    a : numpy.ndarray of shape (n_samples,)
        Numeric treatment values.
    x : numpy.ndarray of shape (n_samples, n_covariates) or None, optional
        Observed covariates, or None to omit covariate columns.

    Returns
    -------
    numpy.ndarray of shape (n_samples, n_features)
        Design matrix with ``n_features = 2 + n_proxies + n_covariates``
        columns (with zero covariate columns if ``x`` is None).
    """
    if x is not None:
        return np.column_stack((np.ones(len(a)), w, a, x))
    else:
        return np.column_stack((np.ones(len(a)), w, a))

def construct_instrument(z, a, x=None):
    """Construct the default additive instrument feature matrix.

    Stack an intercept, the negative control exposures, treatment and optional
    covariates in that order. No categorical encoding or interaction terms
    are added automatically.

    Parameters
    ----------
    z : numpy.ndarray of shape (n_samples, n_proxies)
        Observed negative control exposures.
    a : numpy.ndarray of shape (n_samples,)
        Numeric treatment values.
    x : numpy.ndarray of shape (n_samples, n_covariates) or None, optional
        Observed covariates, or None to omit covariate columns.

    Returns
    -------
    numpy.ndarray of shape (n_samples, n_features)
        Design matrix with ``n_features = 2 + n_proxies + n_covariates``
        columns (with zero covariate columns if ``x`` is None).
    """
    if x is not None:
        return np.column_stack((np.ones(len(a)), z, a, x))
    else:
        return np.column_stack((np.ones(len(a)), z, a))

class ProximalGMM(BaseProximalOR):

    """Estimate a linear-in-parameters outcome bridge by the generalized 
    method of moments (GMM), and use it for subsequent causal effect 
    estimation and inference.

    Construct bridge features and instrument functions and minimize the
    quadratic form of the sample moment vector. The moment for each
    observation is the bridge residual multiplied by the instrument vector.

    Parameters
    ----------
    treatment_type : str, default="binary"
        Label describing the treatment type; must be ``"binary"``,
        ``"polytomous"`` or ``"continuous"``. The current implementation
        stores this label but does not use it to automatically encode treatments 
        or select features. Users should supply appropriate feature
        functions, including indicator columns for categorical treatments
        when needed.
    weighting_type : {"identity", "2sls", "optimal"}, default="optimal"
        GMM weighting matrix strategy:

        - ``"identity"``: identity matrix.
        - ``"2sls"``: inverse of the empirical second moment of instruments.
        - ``"optimal"``: the optimal weighting matrix from two-step GMM.
    construct_features : callable, optional
        Function called as ``f(w=w, a=a, x=x)`` that returns the numeric
        bridge design matrix of shape (n_samples, n_features).
        Defaults to :func:`construct_features`.
    construct_instrument : callable, optional
        Function called as ``f(z=z, a=a, x=x)`` that returns the numeric
        instrument matrix of shape (n_samples, n_instruments).
        Defaults to :func:`construct_instrument`.

    Attributes
    ----------
    theta_hat : numpy.ndarray of shape (n_features,)
        Estimated bridge coefficients, available after fitting.
    is_fitted : bool
        Whether fitting has completed successfully.
    y, a, z, w, x : numpy.ndarray or None
        Original input arrays retained after fitting (``x`` may be None).

    Notes
    -----
    The bridge is linear in its coefficients but its features may be nonlinear.
    Custom functions must accept the keyword arguments shown above, including
    ``x=None`` if no covariates are used, and preserve column ordering.
    The number of instruments must be at least the number of bridge features,
    and the relevant moment and weighting matrices must have adequate rank.
    With full rank, all three weighting choices yield the same estimates in
    just-identified models, whereas they may differ in overidentified models.
    The ``"2sls"`` choice is algebraically equivalent to proximal 2SLS under
    full rank. The ``"optimal"`` choice targets the efficient GMM weighting
    matrix under regularity conditions.

    No regularization is applied. Weak identification or singular moment
    matrices can lead to instability or failed fits. Causal estimation and
    bootstrap inference are inherited from :class:`~py_pci.base.BaseProximalOR`.

    See Also
    --------
    py_pci.p2sls.Proximal2SLS : Proximal two-stage least squares.
    """
    def __init__(self, treatment_type="binary", weighting_type="optimal", 
                 construct_features=construct_features, 
                 construct_instrument=construct_instrument):
        """Initialize the estimator with the specified feature functions and configuration."""
        super().__init__(treatment_type=treatment_type)
        self.construct_features = construct_features
        self.construct_instrument = construct_instrument
        self.weighting_type = weighting_type

    def _new_unfitted(self):
        """Return a new unfitted estimator with the same configuration for bootstrap refitting."""
        return ProximalGMM(
            treatment_type=self.treatment_type,
            weighting_type=self.weighting_type,
            construct_features=self.construct_features,
            construct_instrument=self.construct_instrument
        )

    def fit(self, y, a, z, w, x=None):
        """Fit the outcome bridge using proximal GMM.

        Construct the bridge and instrument matrices, compute the selected GMM
        weighting matrix, and solve the linear GMM normal equations.

        Parameters
        ----------
        y : array_like of shape (n_samples,)
            Observed scalar outcomes.
        a : array_like of shape (n_samples,)
            Observed numeric treatment values.
        z : array_like of shape (n_samples, n_nce)
            Negative control exposures (treatment-inducing proxies).
        w : array_like of shape (n_samples, n_nco)
            Negative control outcomes (outcome-inducing proxies).
        x : array_like of shape (n_samples, n_covariates) or None, optional
            Observed covariates. Use None if no observed covariates are included.

        Returns
        -------
        None
            Update the estimator in place; store the estimated bridge
            coefficients, the original input arrays and the fitting state.

        Raises
        ------
        numpy.linalg.LinAlgError
            If a matrix required by a linear solve is singular.

        Notes
        -----
        Call :meth:`fit` first. This method only evaluates the bridge function; 
        for estimating the mean potential outcome or the average treatment effect, 
        use :meth:`estimate_mean` or :meth:`estimate_ate`, respectively.
        """
        y = np.array(y)
        a = np.array(a)
        z = np.array(z)
        w = np.array(w)
        x = np.array(x) if x is not None else None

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
        """Evaluate the fitted outcome bridge for supplied observations.

        Construct the bridge feature matrix with the configured feature function
        and multiply by the estimated coefficient vector.

        Parameters
        ----------
        w : array_like of shape (n_samples, n_nco)
            Negative control outcomes for the observations to evaluate.
        a : array_like of shape (n_samples,)
            Treatment values at which to evaluate the bridge, one per observation.
        x : array_like of shape (n_samples, n_covariates) or None, optional
            Observed covariates, with the same structure as in fitting. Use None
            if the fitted bridge does not require covariates.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Estimated bridge values, one for each row of the supplied inputs.

        Raises
        ------
        ValueError
            If the estimator has not been fitted.

        Notes
        -----
        Call :meth:`fit` first. The input columns and custom feature output must
        match the specification used for fitting. These are evaluations of an
        outcome bridge, not necessarily predictions of observed outcomes.
        For causal marginalization over the fitting sample, use
        :meth:`estimate_mean`.
        """
        a = np.array(a)
        w = np.array(w)
        x = np.array(x) if x is not None else None
        self._check_is_fitted()
        D_new = self.construct_features(w=w, a=a, x=x)
        return D_new @ self.theta_hat

    def _moment_conditions(self, D, Z, y, theta):
        """Return observation-level GMM moment contributions by multiplying the instrument rows by bridge residuals. The result has shape (n_samples, n_instruments)."""
        residuals = y - D @ theta
        moments = Z * residuals[:, None]
        return moments

    def _weighting_matrix(self, Z, D, y):
        """Construct the selected GMM weighting matrix from the instrument and bridge designs. For optimal weighting, first fit identity-weighted GMM and invert the empirical second moment matrix of its moment contributions."""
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