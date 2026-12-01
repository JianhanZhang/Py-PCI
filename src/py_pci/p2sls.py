'''The proximal 2-stage least squares (2SLS) method.'''
import numpy as np
from .base import BaseProximalOR

def construct_features_stage2(w, a, x=None):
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

def construct_features_stage1(z, a, x=None):
    """Construct the default additive first-stage feature matrix.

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

class Proximal2SLS(BaseProximalOR):

    """Estimate a linear-in-parameters outcome bridge by proximal 2SLS, and use 
    it for subsequent causal effect estimation and inference.

    Given a bridge design matrix and a first-stage instrument design matrix,
    project the bridge features onto the instrument features by least squares,
    then regress the observed outcome on the projected features. Predictions
    use the original bridge features and the estimated second-stage coefficients.

    Parameters
    ----------
    treatment_type : str, default="binary"
        Label describing the treatment type; must be ``"binary"``,
        ``"polytomous"`` or ``"continuous"``. The current implementation
        stores this label but does not use it to automatically encode treatments 
        or select features. Users should supply appropriate feature
        functions, including indicator columns for categorical treatments
        when needed.
    construct_features_stage1 : callable, optional
        Function called as ``f(z=z, a=a, x=x)`` that returns the numeric
        first-stage design matrix of shape (n_samples, n_instruments).
        Defaults to :func:`construct_features_stage1`.
    construct_features_stage2 : callable, optional
        Function called as ``f(w=w, a=a, x=x)`` that returns the numeric
        bridge design matrix of shape (n_samples, n_features).
        Defaults to :func:`construct_features_stage2`.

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
    The bridge is linear in its coefficients but its features may be nonlinear
    functions of the inputs. Custom functions must accept the keyword
    arguments shown above, including ``x=None`` when covariates are absent.
    Use consistent feature ordering at fit and prediction time. Identification
    requires adequate instrument relevance and rank; the least-squares solver
    can return a solution even for a rank-deficient design, so users should
    check identification and numerical stability.

    Under full rank, the estimator is algebraically equivalent to proximal
    GMM with 2SLS weighting. Causal estimation and ordinary row bootstrap
    inference are inherited from :class:`~py_pci.base.BaseProximalOR`.

    See Also
    --------
    py_pci.pgmm.ProximalGMM : Proximal GMM estimation.
    """
    def __init__(self, treatment_type="binary", 
                 construct_features_stage1=construct_features_stage1, 
                 construct_features_stage2=construct_features_stage2):
        """Initialize the estimator with the specified feature functions and configuration."""
        super().__init__(treatment_type=treatment_type)
        self.construct_features_stage1 = construct_features_stage1
        self.construct_features_stage2 = construct_features_stage2

    def _new_unfitted(self):
        """Return a new unfitted estimator with the same configuration for bootstrap refitting."""
        return Proximal2SLS(
            treatment_type=self.treatment_type,
            construct_features_stage1=self.construct_features_stage1,
            construct_features_stage2=self.construct_features_stage2
        )

    def fit(self, y, a, z, w, x=None):
        """Fit the outcome bridge using proximal two-stage least squares.

        Project bridge features onto the first-stage features using least squares,
        then regress the outcome on the projected bridge features.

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

        Notes
        -----
        All inputs must correspond to the same observations in the same order.
        Use numeric NumPy arrays with finite values, a one-dimensional outcome
        and treatment, and two-dimensional proxy and covariate matrices. Input 
        arrays are retained by reference for future estimation and resampling; 
        do not modify them after fitting.
        """
        y = np.array(y)
        a = np.array(a)
        z = np.array(z)
        w = np.array(w)
        x = np.array(x) if x is not None else None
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
        AttributeError
            If called before fitting, because the bridge coefficients have not
            yet been estimated.

        Notes
        -----
        Call :meth:`fit` first. This method only evaluates the bridge function; 
        for estimating the mean potential outcome or the average treatment effect, 
        use :meth:`estimate_mean` or :meth:`estimate_ate`, respectively.
        """
        a = np.array(a)
        w = np.array(w)
        x = np.array(x) if x is not None else None
        self._check_is_fitted()
        D_new = self.construct_features_stage2(w=w, a=a, x=x)
        return D_new @ self.theta_hat
