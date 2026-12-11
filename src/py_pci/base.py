'''Base class of proximal outcome regression methods.'''
from abc import ABC, abstractmethod
import numpy as np
from joblib import Parallel, delayed, parallel_config
from .utils import bootstrap_ci

class BaseProximalOR(ABC):

    """Abstract base class for proximal outcome regression estimators.

    Subclasses implement bridge fitting and prediction, while this class
    provides potential outcome means, pairwise average treatment effects,
    and bootstrap-based inference. Call ``fit`` on a concrete estimator
    before calling its estimation or inference methods.

    Parameters
    ----------
    treatment_type : str, default="binary"
        Label describing the treatment type; must be ``"binary"``,
        ``"polytomous"`` or ``"continuous"``. The current implementation
        stores this label but does not use it to automatically encode treatments 
        or select features. Users should supply appropriate feature
        functions, including indicator columns for categorical treatments
        when needed.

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
    The causal interpretation requires suitable proximal identification
    assumptions, including valid proxies and an identified, correctly
    specified outcome bridge. Bootstrap inference resamples independent
    observations; it is not designed for clustered or time-series data.
    The arrays inputted during training are retained by the concrete estimators.
    Do not modify them after fitting.
    """
    def __init__(self, treatment_type="binary"):
        """Initialize the treatment label and unfitted state."""
        self.treatment_type = treatment_type
        self.is_fitted = False

    def _check_is_fitted(self):
        """Raise ValueError if the estimator has not been fitted."""
        if not self.is_fitted:
            raise ValueError("The model is not fitted yet. Please call the 'fit' method first.")

    @abstractmethod
    def _new_unfitted(self):
        """Create an unfitted estimator of the same type and configuration for bootstrap refitting."""
        pass

    @abstractmethod
    def fit(self, y, a, z, w, x=None):
        """Fit an outcome bridge to observed data.

        Subclasses implement the estimation algorithm and retain the inputs
        for subsequent causal estimation and bootstrap inference.

        Parameters
        ----------
        y : numpy.ndarray of shape (n_samples,)
            Observed scalar outcomes.
        a : numpy.ndarray of shape (n_samples,)
            Observed numeric treatment values.
        z : numpy.ndarray of shape (n_samples, n_nce)
            Negative control exposures (treatment-inducing proxies).
        w : numpy.ndarray of shape (n_samples, n_nco)
            Negative control outcomes (outcome-inducing proxies).
        x : numpy.ndarray of shape (n_samples, n_covariates) or None, optional
            Observed covariates. Use None if no observed covariates are included.

        Returns
        -------
        None
            The estimator is updated in place.
        """
        pass

    @abstractmethod
    def predict_bridge(self, w, a, x=None):
        """Evaluate the fitted outcome bridge at supplied observations.

        Parameters
        ----------
        w : numpy.ndarray of shape (n_samples, n_nco)
            Negative control outcomes for the observations to evaluate.
        a : numpy.ndarray of shape (n_samples,)
            Treatment values at which to evaluate the bridge, one per observation.
        x : numpy.ndarray of shape (n_samples, n_covariates) or None, optional
            Observed covariates, with the same structure as in fitting. Use None
            if the fitted bridge does not require covariates.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Fitted bridge values, one per observation.

        Notes
        -----
        This method only evaluates the bridge function; for estimating the mean 
        potential outcome or the average treatment effect, use :meth:`estimate_mean` 
        or :meth:`estimate_ate`, respectively.
        """
        pass

    # Causal estimation
    def estimate_mean(self, a_list):
        """Estimate marginal potential outcome means at specified treatment levels.

        For each treatment level, evaluate the fitted bridge with treatment
        fixed to that level and average over the observed negative control
        outcomes and covariates from the fitting data.

        Parameters
        ----------
        a_list : array_like of shape (n_levels,)
            Treatment levels at which to estimate the potential outcome mean.
            Supply a one-dimensional sequence of scalar values, even for a single
            treatment level.

        Returns
        -------
        numpy.ndarray of shape (n_levels,)
            Estimated potential outcome means, in the order of ``a_list``.

        Raises
        ------
        ValueError
            If the estimator has not been fitted.

        Notes
        -----
        The plug-in estimator is the empirical average of the fitted bridge,
        ``mean(h(W_i, a, X_i))``. Its causal interpretation relies on proximal
        identification assumptions. 

        Examples
        --------
        After fitting a model, use ``model.estimate_mean(a_list=[0, 1])`` to
        estimate the two potential outcome means for a binary treatment.

        See Also
        --------
        estimate_ate : Estimate pairwise contrasts of potential outcome means 
        (i.e. the average treatment effect).
        bootstrap_ci_for_mean : Construct pointwise confidence intervals.
        """
        self._check_is_fitted()

        means = np.zeros(len(a_list))
        for i in range(len(a_list)):
            a = np.full(len(self.w), a_list[i])
            means[i] = np.mean(self.predict_bridge(w=self.w, a=a, x=self.x))

        return means

    def estimate_ate(self, a0_list, a1_list):
        """Estimate average treatment effects for paired treatment contrasts.

        Each contrast is the estimated potential outcome mean at the comparison
        level minus that at the corresponding reference level.

        Parameters
        ----------
        a0_list : array_like of shape (n_contrasts,)
            Reference treatment levels for the contrasts.
        a1_list : array_like of shape (n_contrasts,)
            Comparison treatment levels, paired elementwise with ``a0_list``.
            Both sequences must have the same length.

        Returns
        -------
        numpy.ndarray of shape (n_contrasts,)
            Estimated contrasts in input order, with element ``i`` equal to
            ``mu(a1_list[i]) - mu(a0_list[i])``.

        Raises
        ------
        ValueError
            If the estimator has not been fitted or :meth:`a0_list` and 
            :meth:`a1_list` have different lengths.

        Notes
        -----
        The contrasts are paired elementwise rather than formed as a Cartesian product.
        Causal interpretation requires the proximal identification assumptions.

        Examples
        --------
        For a fitted model, ``model.estimate_ate(a0_list=[0, 0], a1_list=[1, 2])``
        estimates the effect of treatment level 1 relative to level 0 and 
        the effect of treatment level 2 relative to level 0.

        See Also
        --------
        estimate_mean : Estimate marginal potential outcome means.
        bootstrap_ci_for_ate : Construct pointwise confidence intervals.
        """
        self._check_is_fitted()
        if len(a0_list) != len(a1_list):
            raise ValueError("a0_list and a1_list must have the same length.")
        return self.estimate_mean(a1_list) - self.estimate_mean(a0_list)

    def _fit_bootstrap_model(self, indices):
        """Fit a new estimator on a single bootstrap sample."""
        y_b = self.y[indices]
        a_b = self.a[indices]
        z_b = self.z[indices]
        w_b = self.w[indices]
        x_b = self.x[indices] if self.x is not None else None

        model_b = self._new_unfitted()
        model_b.fit(y=y_b, a=a_b, z=z_b, w=w_b, x=x_b)

        return model_b

    # Bootstrap-based inference
    def bootstrap_models(self, n_bootstrap=500, n_jobs=1, random_state=None):
        """Refit the estimator on nonparametric bootstrap samples.

        Draw samples of the original size with replacement from the fitted data.
        Resample all observed variables using the same row indices and, for each 
        bootstrap sample, fit a new model with the original configuration.

        Parameters
        ----------
        n_bootstrap : int, default=500
            Number of bootstrap replications. Must be at least 2.
        n_jobs : int, default=1
            Number of parallel jobs to run. If -1, use all available cores.
        random_state : int, numpy.random.Generator or None, optional
            Random seed or generator accepted by ``numpy.random.default_rng``.
            An integer seed makes the bootstrap resampling reproducible. A supplied
            generator is used directly and its state advances. If None, a new
            generator is initialized from nondeterministic entropy.

        Returns
        -------
        list of BaseProximalOR
            A list of ``n_bootstrap`` newly fitted estimators of the same concrete
            class as this estimator.

        Raises
        ------
        ValueError
            If the estimator has not been fitted or ``n_bootstrap`` is less than 2.

        Notes
        -----
        This is an ordinary row bootstrap for independent observations. The
        original fitted estimator is not refitted. 
        Storing all fitted bootstrap models can require substantial memory.
        Reuse the returned list of bootstrap models in the variance, standard 
        error and confidence interval methods to avoid unnecessary refitting.

        Examples
        --------
        For a fitted model, generate a reusable collection with
        ``models = model.bootstrap_models(n_bootstrap=200, random_state=607)``.
        Then pass ``n_bootstrap=200, bootstrap_models=models`` to the inference methods.
        """
        self._check_is_fitted()
        if n_bootstrap < 2:
            raise ValueError("n_bootstrap must be at least 2.")

        rng = np.random.default_rng(random_state)
        n = len(self.y)

        bootstrap_indices = (rng.choice(n, size=n, replace=True) for _ in range(n_bootstrap))

        if n_jobs == 1:
            bootstrap_models = [self._fit_bootstrap_model(indices) for indices in bootstrap_indices]
        else:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                bootstrap_models = Parallel(n_jobs=n_jobs)(
                    delayed(self._fit_bootstrap_model)(indices) for indices in bootstrap_indices
                )

        return bootstrap_models

    def _bootstrap_means(self, a_list, n_bootstrap, n_jobs, bootstrap_models=None, random_state=None):
        """Compute potential outcome means across bootstrap models, and return an array of shape (n_levels, n_bootstrap). Generate the bootstrap models if none are supplied."""
        self._check_is_fitted()
        if bootstrap_models is not None:
            if n_bootstrap != len(bootstrap_models):
                raise ValueError("Number of models in bootstrap_models must equal n_bootstrap.")
            elif n_bootstrap < 2:
                raise ValueError("Number of models in bootstrap_models must be at least 2.")
        else:
            bootstrap_models = self.bootstrap_models(n_bootstrap=n_bootstrap, n_jobs=n_jobs, random_state=random_state)

        # Compute the mean for every bootstrap model
        bootstrap_means = np.zeros((len(a_list), n_bootstrap))
        for i, model_b in enumerate(bootstrap_models):
            bootstrap_means[:, i] = model_b.estimate_mean(a_list=a_list)

        return bootstrap_means

    def _bootstrap_ates(self, a0_list, a1_list, n_bootstrap, n_jobs, bootstrap_models=None, random_state=None):
        """Compute paired ATE contrasts across bootstrap models, and return an array of shape (n_contrasts, n_bootstrap). Generate the bootstrap models if none are supplied."""
        self._check_is_fitted()

        if len(a0_list) != len(a1_list):
            raise ValueError("a0_list and a1_list must have the same length.")
        elif n_bootstrap < 2:
            raise ValueError("Number of models in bootstrap_models must be at least 2.")

        if bootstrap_models is not None:
            if n_bootstrap != len(bootstrap_models):
                raise ValueError("Number of models in bootstrap_models must equal n_bootstrap.")
        else:
            bootstrap_models = self.bootstrap_models(n_bootstrap=n_bootstrap, n_jobs=n_jobs, random_state=random_state)

        # Compute the ATE for every bootstrap model
        bootstrap_ates = np.zeros((len(a0_list), n_bootstrap))
        for i, model_b in enumerate(bootstrap_models):
            bootstrap_ates[:, i] = model_b.estimate_ate(a0_list=a0_list, a1_list=a1_list)

        return bootstrap_ates

    def bootstrap_variance_for_mean(self, a_list, n_bootstrap, n_jobs=1, bootstrap_models=None, random_state=None):
        """Estimate bootstrap variance for potential outcome means.

        Compute the sample variance of the bootstrap estimates for each requested
        treatment level, using a denominator of ``n_bootstrap - 1`` for the
        variance calculation.

        Parameters
        ----------
        a_list : array_like of shape (n_levels,)
            Treatment levels at which to estimate the potential outcome mean.
            Supply a one-dimensional sequence of scalar values, even for a single
            treatment level.
        n_bootstrap : int
            Number of bootstrap replications, at least 2.
        n_jobs : int, default=1
            Number of parallel jobs to run. If -1, use all available cores.
        bootstrap_models : list of BaseProximalOR or None, optional
            Previously fitted bootstrap models from :meth:`bootstrap_models`.
            Supply exactly ``n_bootstrap`` models generated from the same original
            data and estimator configuration. If None, the method will automatically 
            generate new bootstrap models.
        random_state : int, numpy.random.Generator or None, optional
            Random seed or generator accepted by ``numpy.random.default_rng``.
            An integer seed makes the bootstrap resampling reproducible. A supplied
            generator is used directly and its state advances. If None, a new
            generator is initialized from nondeterministic entropy. Ignored when
            ``bootstrap_models`` is supplied.

        Returns
        -------
        numpy.ndarray of shape (n_levels,)
            Bootstrap variance estimates in the order of the requested
            treatment levels.

        Raises
        ------
        ValueError
            If the estimator has not been fitted, fewer than two bootstrap
            replications are requested, or the supplied model count does not
            equal ``n_bootstrap``.

        Notes
        -----
        The ordinary nonparametric bootstrap assumes independent observations.
        If :meth:`bootstrap_models=None`, then each call generates and fits a new set
        of bootstrap models. Reuse fitted models to obtain all inference summaries
        from the same resamples.

        See Also
        --------
        bootstrap_models : Generate reusable bootstrap models.
        bootstrap_ci_for_mean : Construct pointwise confidence intervals.
        """
        bootstrap_means = self._bootstrap_means(a_list=a_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.var(bootstrap_means, ddof=1, axis=1)

    def bootstrap_variance_for_ate(self, a0_list, a1_list, n_bootstrap, n_jobs=1, bootstrap_models=None, random_state=None):
        """Estimate bootstrap variance for average treatment effect contrasts.

        Compute the sample variance of the bootstrap estimates for each requested
        contrast, using a denominator of ``n_bootstrap - 1`` for the
        variance calculation.

        Parameters
        ----------
        a0_list : array_like of shape (n_contrasts,)
            Reference treatment levels for the contrasts.
        a1_list : array_like of shape (n_contrasts,)
            Comparison treatment levels, paired elementwise with ``a0_list``.
            Both sequences must have the same length.
        n_bootstrap : int
            Number of bootstrap replications, at least 2.
        n_jobs : int, default=1
            Number of parallel jobs to run. If -1, use all available cores.
        bootstrap_models : list of BaseProximalOR or None, optional
            Previously fitted bootstrap models from :meth:`bootstrap_models`.
            Supply exactly ``n_bootstrap`` models generated from the same original
            data and estimator configuration. If None, the method will automatically 
            generate new bootstrap models.
        random_state : int, numpy.random.Generator or None, optional
            Random seed or generator accepted by ``numpy.random.default_rng``.
            An integer seed makes the bootstrap resampling reproducible. A supplied
            generator is used directly and its state advances. If None, a new
            generator is initialized from nondeterministic entropy. Ignored when
            ``bootstrap_models`` is supplied.

        Returns
        -------
        numpy.ndarray of shape (n_contrasts,)
            Bootstrap variance estimates in the order of the requested
            contrasts.

        Raises
        ------
        ValueError
            If the estimator has not been fitted, fewer than two bootstrap
            replications are requested, or the supplied model count does not
            equal ``n_bootstrap``.
            Also raised if the treatment sequences have different lengths.

        Notes
        -----
        The ordinary nonparametric bootstrap assumes independent observations.
        If :meth:`bootstrap_models=None`, then each call generates and fits a new set
        of bootstrap models. Reuse fitted models to obtain all inference summaries
        from the same resamples.

        See Also
        --------
        bootstrap_models : Generate reusable bootstrap models.
        bootstrap_ci_for_ate : Construct pointwise confidence intervals.
        """
        bootstrap_ates = self._bootstrap_ates(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.var(bootstrap_ates, ddof=1, axis=1)

    def bootstrap_std_for_mean(self, a_list, n_bootstrap, n_jobs=1, bootstrap_models=None, random_state=None):
        """Estimate bootstrap standard error for potential outcome means.

        Compute the sample standard deviation of the bootstrap estimates for each requested
        treatment level, using a denominator of ``n_bootstrap - 1`` for the
        variance calculation.

        Parameters
        ----------
        a_list : array_like of shape (n_levels,)
            Treatment levels at which to estimate the potential outcome mean.
            Supply a one-dimensional sequence of scalar values, even for a single
            treatment level.
        n_bootstrap : int
            Number of bootstrap replications, at least 2.
        n_jobs : int, default=1
            Number of parallel jobs to run. If -1, use all available cores.
        bootstrap_models : list of BaseProximalOR or None, optional
            Previously fitted bootstrap models from :meth:`bootstrap_models`.
            Supply exactly ``n_bootstrap`` models generated from the same original
            data and estimator configuration. If None, the method will automatically 
            generate new bootstrap models.
        random_state : int, numpy.random.Generator or None, optional
            Random seed or generator accepted by ``numpy.random.default_rng``.
            An integer seed makes the bootstrap resampling reproducible. A supplied
            generator is used directly and its state advances. If None, a new
            generator is initialized from nondeterministic entropy. Ignored when
            ``bootstrap_models`` is supplied.

        Returns
        -------
        numpy.ndarray of shape (n_levels,)
            Bootstrap standard error estimates in the order of the requested
            treatment levels.

        Raises
        ------
        ValueError
            If the estimator has not been fitted, fewer than two bootstrap
            replications are requested, or the supplied model count does not
            equal ``n_bootstrap``.

        Notes
        -----
        The ordinary nonparametric bootstrap assumes independent observations.
        If :meth:`bootstrap_models=None`, then each call generates and fits a new set
        of bootstrap models. Reuse fitted models to obtain all inference summaries
        from the same resamples.

        See Also
        --------
        bootstrap_models : Generate reusable bootstrap models.
        bootstrap_ci_for_mean : Construct pointwise confidence intervals.
        """
        bootstrap_means = self._bootstrap_means(a_list=a_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.std(bootstrap_means, ddof=1, axis=1)

    def bootstrap_std_for_ate(self, a0_list, a1_list, n_bootstrap, n_jobs=1, bootstrap_models=None, random_state=None):
        """Estimate bootstrap standard error for average treatment effect contrasts.

        Compute the sample standard deviation of the bootstrap estimates for each requested
        contrast, using a denominator of ``n_bootstrap - 1`` for the
        variance calculation.

        Parameters
        ----------
        a0_list : array_like of shape (n_contrasts,)
            Reference treatment levels for the contrasts.
        a1_list : array_like of shape (n_contrasts,)
            Comparison treatment levels, paired elementwise with ``a0_list``.
            Both sequences must have the same length.
        n_bootstrap : int
            Number of bootstrap replications, at least 2.
        n_jobs : int, default=1
            Number of parallel jobs to run. If -1, use all available cores.
        bootstrap_models : list of BaseProximalOR or None, optional
            Previously fitted bootstrap models from :meth:`bootstrap_models`.
            Supply exactly ``n_bootstrap`` models generated from the same original
            data and estimator configuration. If None, the method will automatically 
            generate new bootstrap models.
        random_state : int, numpy.random.Generator or None, optional
            Random seed or generator accepted by ``numpy.random.default_rng``.
            An integer seed makes the bootstrap resampling reproducible. A supplied
            generator is used directly and its state advances. If None, a new
            generator is initialized from nondeterministic entropy. Ignored when
            ``bootstrap_models`` is supplied.

        Returns
        -------
        numpy.ndarray of shape (n_contrasts,)
            Bootstrap standard error estimates in the order of the requested
            contrasts.

        Raises
        ------
        ValueError
            If the estimator has not been fitted, fewer than two bootstrap
            replications are requested, or the supplied model count does not
            equal ``n_bootstrap``.
            Also raised if the treatment sequences have different lengths.

        Notes
        -----
        The ordinary nonparametric bootstrap assumes independent observations.
        If :meth:`bootstrap_models=None`, then each call generates and fits a new set
        of bootstrap models. Reuse fitted models to obtain all inference summaries
        from the same resamples.

        See Also
        --------
        bootstrap_models : Generate reusable bootstrap models.
        bootstrap_ci_for_ate : Construct pointwise confidence intervals.
        """
        bootstrap_ates = self._bootstrap_ates(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        return np.std(bootstrap_ates, ddof=1, axis=1)

    def bootstrap_ci_for_mean(self, a_list, n_bootstrap, n_jobs=1, confidence_level=0.95, method="percentile", point_estimates=None, bootstrap_models=None, random_state=None):
        """Construct pointwise bootstrap confidence intervals for potential outcome means.

        Use the fitted bridge estimates from nonparametric bootstrap samples to
        construct either percentile or normal-approximation intervals.

        Parameters
        ----------
        a_list : array_like of shape (n_levels,)
            Treatment levels at which to estimate the potential outcome mean.
            Supply a one-dimensional sequence of scalar values, even for a single
            treatment level.
        n_bootstrap : int
            Number of bootstrap replications, at least 2.
        n_jobs : int, default=1
            Number of parallel jobs to run. If -1, use all available cores.
        confidence_level : float, default=0.95
            Nominal confidence level, strictly between 0 and 1.
        method : {"percentile", "normal"}, default="percentile"
            Interval construction method. The percentile method uses the lower
            and upper empirical bootstrap quantiles. The normal method uses the
            original point estimate plus or minus a standard normal critical
            value times the bootstrap standard error.
        point_estimates : array_like of shape (n_levels,) or None, optional
            Original point estimates in the same order as the requested
            treatment levels. Used only for normal intervals. If None,
            compute the estimates from the original fitted model.
        bootstrap_models : list of BaseProximalOR or None, optional
            Previously fitted bootstrap models from :meth:`bootstrap_models`.
            Supply exactly ``n_bootstrap`` models generated from the same original
            data and estimator configuration. If None, the method will automatically 
            generate new bootstrap models.
        random_state : int, numpy.random.Generator or None, optional
            Random seed or generator accepted by ``numpy.random.default_rng``.
            An integer seed makes the bootstrap resampling reproducible. A supplied
            generator is used directly and its state advances. If None, a new
            generator is initialized from nondeterministic entropy. Ignored when
            ``bootstrap_models`` is supplied.

        Returns
        -------
        numpy.ndarray of shape (n_levels, 2)
            One interval per requested treatment level, in input order.
            Column 0 contains lower bounds and column 1 contains upper bounds.

        Raises
        ------
        ValueError
            If the estimator has not been fitted, fewer than two bootstrap
            replications are requested, or the supplied model count does not
            equal ``n_bootstrap``.
            Also raised for an invalid confidence level or interval method.

        Notes
        -----
        Intervals are marginal (pointwise) rather than simultaneous confidence bands.
        The normal method is centered at the original estimate (or the supplied
        ``point_estimates``) rather than at the bootstrap mean. The percentile method
        uses only bootstrap estimates. Valid coverage requires appropriate
        identification and regularity conditions; weak identification can cause
        unstable estimates and unreliable inference.

        See Also
        --------
        bootstrap_models : Generate reusable bootstrap models.
        bootstrap_std_for_mean : Estimate bootstrap standard errors.
        """
        point_estimates = np.array(point_estimates) if point_estimates is not None else None
        bootstrap_means = self._bootstrap_means(a_list=a_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        if point_estimates is None and method == "normal":
            point_estimates = self.estimate_mean(a_list=a_list)
        return bootstrap_ci(bootstrap_estimates=bootstrap_means, point_estimates=point_estimates, confidence_level=confidence_level, method=method)

    def bootstrap_ci_for_ate(self, a0_list, a1_list, n_bootstrap, n_jobs=1, confidence_level=0.95, method="percentile", point_estimates=None, bootstrap_models=None, random_state=None):
        """Construct pointwise bootstrap confidence intervals for average treatment effect contrasts.

        Use the fitted bridge estimates from nonparametric bootstrap samples to
        construct either percentile or normal-approximation intervals.

        Parameters
        ----------
        a0_list : array_like of shape (n_contrasts,)
            Reference treatment levels for the contrasts.
        a1_list : array_like of shape (n_contrasts,)
            Comparison treatment levels, paired elementwise with ``a0_list``.
            Both sequences must have the same length.
        n_bootstrap : int
            Number of bootstrap replications, at least 2.
        n_jobs : int, default=1
            Number of parallel jobs to run. If -1, use all available cores.
        confidence_level : float, default=0.95
            Nominal confidence level, strictly between 0 and 1.
        method : {"percentile", "normal"}, default="percentile"
            Interval construction method. The percentile method uses the lower
            and upper empirical bootstrap quantiles. The normal method uses the
            original point estimate plus or minus a standard normal critical
            value times the bootstrap standard error.
        point_estimates : array_like of shape (n_contrasts,) or None, optional
            Original point estimates in the same order as the requested
            contrasts. Used only for normal intervals. If None,
            compute the estimates from the original fitted model.
        bootstrap_models : list of BaseProximalOR or None, optional
            Previously fitted bootstrap models from :meth:`bootstrap_models`.
            Supply exactly ``n_bootstrap`` models generated from the same original
            data and estimator configuration. If None, the method will automatically 
            generate new bootstrap models.
        random_state : int, numpy.random.Generator or None, optional
            Random seed or generator accepted by ``numpy.random.default_rng``.
            An integer seed makes the bootstrap resampling reproducible. A supplied
            generator is used directly and its state advances. If None, a new
            generator is initialized from nondeterministic entropy. Ignored when
            ``bootstrap_models`` is supplied.

        Returns
        -------
        numpy.ndarray of shape (n_contrasts, 2)
            One interval per requested contrast, in input order.
            Column 0 contains lower bounds and column 1 contains upper bounds.

        Raises
        ------
        ValueError
            If the estimator has not been fitted, fewer than two bootstrap
            replications are requested, or the supplied model count does not
            equal ``n_bootstrap``.
            Also raised if the treatment sequences have different lengths.
            Also raised for an invalid confidence level or interval method.

        Notes
        -----
        Intervals are marginal (pointwise) rather than simultaneous confidence bands.
        The normal method is centered at the original estimate (or the supplied
        ``point_estimates``) rather than at the bootstrap mean. The percentile method
        uses only bootstrap estimates. Valid coverage requires appropriate
        identification and regularity conditions; weak identification can cause
        unstable estimates and unreliable inference.

        See Also
        --------
        bootstrap_models : Generate reusable bootstrap models.
        bootstrap_std_for_ate : Estimate bootstrap standard errors.
        """
        point_estimates = np.array(point_estimates) if point_estimates is not None else None

        bootstrap_ates = self._bootstrap_ates(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        if point_estimates is None and method == "normal":
            point_estimates = self.estimate_ate(a0_list=a0_list, a1_list=a1_list)
        return bootstrap_ci(bootstrap_estimates=bootstrap_ates, point_estimates=point_estimates, confidence_level=confidence_level, method=method)
