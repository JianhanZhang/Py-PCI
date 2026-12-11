"""High-level workflows for proximal causal estimation and bootstrap inference."""

import numpy as np
import pandas as pd

def run_ate_pipeline(a0_list, 
                     a1_list, 
                     pci_methods,
                     outcome, 
                     treatment, 
                     nce, 
                     nco, 
                     covariates=None, 
                     n_bootstrap=500, 
                     n_jobs=1, 
                     confidence_level=0.95, 
                     ci_method="percentile", 
                     random_state=None):
    """Fit multiple PCI estimators and estimate average treatment effects for paired contrasts.

    For each supplied estimator, fit the outcome bridge, compute point
    estimates, generate bootstrap models once, and reuse the models to
    compute standard errors and confidence intervals. Combine the results
    into a single pandas DataFrame.

    Parameters
    ----------
    a0_list : array_like of shape (n_contrasts,)
        Reference treatment levels for the contrasts.
    a1_list : array_like of shape (n_contrasts,)
        Comparison treatment levels, paired elementwise with ``a0_list``.
        Both sequences must have the same length.
    pci_methods : dict of str to BaseProximalOR
        Nonempty mapping from user-defined method labels to estimator instances.
        That is, the keys are user-defined labels (names) of the methods, and the 
        values are the actual initialized instances of the corresponding estimator.
        Each instance is fitted again in the method, replacing any previous fitted 
        state.
    outcome : array_like of shape (n_samples,)
        Observed scalar outcomes.
    treatment : array_like of shape (n_samples,)
        Observed numeric treatment values.
    nce : array_like of shape (n_samples, n_nce)
        Negative control exposures (treatment-inducing proxies).
    nco : array_like of shape (n_samples, n_nco)
        Negative control outcomes (outcome-inducing proxies).
    covariates : array_like of shape (n_samples, n_covariates) or None, optional
        Observed covariates, or None if no observed covariates are included.
    n_bootstrap : int, default=500
        Number of bootstrap replications per estimator, at least 2.
    n_jobs : int, default=1
        Number of parallel jobs to run. If -1, use all available cores.
    confidence_level : float, default=0.95
        Nominal confidence level, strictly between 0 and 1.
    ci_method : {"percentile", "normal"}, default="percentile"
        Interval construction method. The percentile method uses the lower
        and upper empirical bootstrap quantiles. The normal method uses the
        original point estimate plus or minus a standard normal critical
        value times the bootstrap standard error.
    random_state : int, numpy.random.Generator or None, optional
        Random seed or generator accepted by ``numpy.random.default_rng``.
        An integer seed makes the bootstrap resampling reproducible. A supplied
        generator is used directly and its state advances. If None, a new
        generator is initialized from nondeterministic entropy.

    Returns
    -------
    pandas.DataFrame
        A table with one row per estimator and paired treatment contrast,
        of shape ``(len(pci_methods) * n_contrasts, 7)``. Rows follow the
        mapping's iteration order and the requested contrast order.
        Columns, in order, are:

        - ``pci_method``: Estimator label from the input mapping.
        - ``a0``: Reference treatment level.
        - ``a1``: Comparison treatment level.
        - ``ate_hat``: Estimated potential outcome mean at ``a1`` minus that at ``a0`` i.e. the average treatment effect.
        - ``bootstrap_std``: Bootstrap standard error.
        - ``bootstrap_ci_lower_bound``: Lower confidence interval endpoint.
        - ``bootstrap_ci_upper_bound``: Upper confidence interval endpoint.

    Raises
    ------
    ValueError
        If the treatment contrast sequences are empty or have unequal lengths,
        the estimator mapping is empty, fewer than two bootstrap replications
        are requested, the confidence level is outside (0, 1), or the
        confidence interval method is unsupported.

    Notes
    -----
    All observed arrays must have aligned rows and contain appropriate
    numeric values. The pipeline mutates the supplied estimator instances
    by fitting them on the original data. It assumes independent observations
    for the ordinary row bootstrap and constructs pointwise intervals rather than
    simultaneous confidence bands. The causal interpretation depends on appropriate
    proxy assumptions, bridge specification and identification.

    Examples
    --------
    Given prepared NumPy arrays ``y``, ``a``, ``z``, ``w`` and ``x``, a typical
    binary-treatment analysis is::

        from py_pci.p2sls import Proximal2SLS
        from py_pci.pgmm import ProximalGMM
        from py_pci.pipeline import run_ate_pipeline

        methods = {"P2SLS": Proximal2SLS(), "GMM": ProximalGMM()}
        results = run_ate_pipeline(
            a0_list=[0], a1_list=[1], pci_methods=methods,
            outcome=y, treatment=a, nce=z, nco=w, covariates=x,
            n_bootstrap=200, random_state=607,
        )

    See Also
    --------
    run_potential_outcome_pipeline : Estimate marginal potential outcome means.
    """
    if len(a0_list) == 0:
        raise ValueError("At least one treatment contrast is required.")
    
    if len(a0_list) != len(a1_list):
        raise ValueError(
            "a0_list and a1_list must have the same length."
        )
    
    if len(pci_methods) == 0:
        raise ValueError(
            "At least one PCI method must be provided."
        )

    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be at least 2.")

    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    if ci_method not in ("percentile", "normal"):
        raise ValueError("Invalid confidence interval method.")
    
    results = pd.DataFrame({
        "pci_method": [], 
        "a0": [], 
        "a1": [], 
        "ate_hat": [], 
        "bootstrap_std": [], 
        "bootstrap_ci_lower_bound": [], 
        "bootstrap_ci_upper_bound": []
    })
    for key, value in pci_methods.items():
        value.fit(y=outcome, a=treatment, z=nce, w=nco, x=covariates)
        ate_hat = value.estimate_ate(a0_list=a0_list, a1_list=a1_list)
        bootstrap_models = value.bootstrap_models(n_bootstrap=n_bootstrap, n_jobs=n_jobs, random_state=random_state)
        bootstrap_std = value.bootstrap_std_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        bootstrap_ci = value.bootstrap_ci_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, confidence_level=confidence_level, method=ci_method, point_estimates=ate_hat, bootstrap_models=bootstrap_models, random_state=random_state)

        results_add = pd.DataFrame({
            "pci_method": np.repeat(key, repeats=len(a0_list)), 
            "a0": a0_list, 
            "a1": a1_list, 
            "ate_hat": ate_hat, 
            "bootstrap_std": bootstrap_std, 
            "bootstrap_ci_lower_bound": bootstrap_ci[:, 0], 
            "bootstrap_ci_upper_bound": bootstrap_ci[:, 1]
        })
        results = pd.concat([results, results_add], ignore_index=True)

    return results


def run_potential_outcome_pipeline(a_list, 
                                  pci_methods,
                                  outcome, 
                                  treatment, 
                                  nce, 
                                  nco, 
                                  covariates=None, 
                                  n_bootstrap=500, \
                                  n_jobs=1,
                                  confidence_level=0.95, 
                                  ci_method="percentile", 
                                  random_state=None):
    """Fit multiple PCI estimators and estimate marginal potential outcome means at specified treatment levels.

    For each supplied estimator, fit the outcome bridge, compute point
    estimates, generate bootstrap models once, and reuse the models to
    compute standard errors and confidence intervals. Combine the results
    into a single pandas DataFrame.

    Parameters
    ----------
    a_list : array_like of shape (n_levels,)
        Treatment levels at which to estimate the potential outcome mean.
        Supply a one-dimensional sequence of scalar values, even for a single
        treatment level.
    pci_methods : dict of str to BaseProximalOR
        Nonempty mapping from user-defined method labels to estimator instances.
        That is, the keys are user-defined labels (names) of the methods, and the 
        values are the actual initialized instances of the corresponding estimator.
        Each instance is fitted again in the method, replacing any previous fitted 
        state.
    outcome : array_like of shape (n_samples,)
        Observed scalar outcomes.
    treatment : array_like of shape (n_samples,)
        Observed numeric treatment values.
    nce : array_like of shape (n_samples, n_nce)
        Negative control exposures (treatment-inducing proxies).
    nco : array_like of shape (n_samples, n_nco)
        Negative control outcomes (outcome-inducing proxies).
    covariates : array_like of shape (n_samples, n_covariates) or None, optional
        Observed covariates, or None if no observed covariates are included.
    n_bootstrap : int, default=500
        Number of bootstrap replications per estimator, at least 2.
    n_jobs : int, default=1
        Number of parallel jobs to run. If -1, use all available cores.
    confidence_level : float, default=0.95
        Nominal confidence level, strictly between 0 and 1.
    ci_method : {"percentile", "normal"}, default="percentile"
        Interval construction method. The percentile method uses the lower
        and upper empirical bootstrap quantiles. The normal method uses the
        original point estimate plus or minus a standard normal critical
        value times the bootstrap standard error.
    random_state : int, numpy.random.Generator or None, optional
        Random seed or generator accepted by ``numpy.random.default_rng``.
        An integer seed makes the bootstrap resampling reproducible. A supplied
        generator is used directly and its state advances. If None, a new
        generator is initialized from nondeterministic entropy.

    Returns
    -------
    pandas.DataFrame
        A table with one row per estimator and treatment level,
        of shape ``(len(pci_methods) * n_levels, 6)``. Rows follow the
        mapping's iteration order and the requested treatment level order.
        Columns, in order, are:

        - ``pci_method``: Estimator label from the input mapping.
        - ``a``: Treatment level.
        - ``mean_hat``: Estimated marginal potential outcome mean.
        - ``bootstrap_std``: Bootstrap standard error.
        - ``bootstrap_ci_lower_bound``: Lower confidence interval endpoint.
        - ``bootstrap_ci_upper_bound``: Upper confidence interval endpoint.

    Raises
    ------
    ValueError
        If the treatment-level sequence is empty,
        the estimator mapping is empty, fewer than two bootstrap replications
        are requested, the confidence level is outside (0, 1), or the
        confidence interval method is unsupported.

    Notes
    -----
    All observed arrays must have aligned rows and contain appropriate
    numeric values. The pipeline mutates the supplied estimator instances
    by fitting them on the original data. It assumes independent observations
    for the ordinary row bootstrap and constructs pointwise intervals rather than
    simultaneous confidence bands. The causal interpretation depends on appropriate
    proxy assumptions, bridge specification and identification.

    Examples
    --------
    Given prepared NumPy arrays ``y``, ``a``, ``z``, ``w`` and ``x``, a typical
    binary-treatment analysis is::

        from py_pci.p2sls import Proximal2SLS
        from py_pci.pgmm import ProximalGMM
        from py_pci.pipeline import run_potential_outcome_pipeline

        methods = {"P2SLS": Proximal2SLS(), "GMM": ProximalGMM()}
        results = run_potential_outcome_pipeline(
            a_list=[0, 1], pci_methods=methods,
            outcome=y, treatment=a, nce=z, nco=w, covariates=x,
            n_bootstrap=200, random_state=607,
        )

    See Also
    --------
    run_ate_pipeline : Estimate paired average treatment effect contrasts.
    """
    if len(a_list) == 0:
        raise ValueError("At least one treatment level is required.")
    
    if len(pci_methods) == 0:
        raise ValueError(
            "At least one PCI method must be provided."
        )

    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be at least 2.")

    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    if ci_method not in ("percentile", "normal"):
        raise ValueError("Invalid confidence interval method.")
    
    results = pd.DataFrame({
        "pci_method": [], 
        "a": [], 
        "mean_hat": [], 
        "bootstrap_std": [], 
        "bootstrap_ci_lower_bound": [], 
        "bootstrap_ci_upper_bound": []
    })
    for key, value in pci_methods.items():
        value.fit(y=outcome, a=treatment, z=nce, w=nco, x=covariates)
        ate_hat = value.estimate_mean(a_list=a_list)
        bootstrap_models = value.bootstrap_models(n_bootstrap=n_bootstrap, n_jobs=n_jobs, random_state=random_state)
        bootstrap_std = value.bootstrap_std_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, bootstrap_models=bootstrap_models, random_state=random_state)
        bootstrap_ci = value.bootstrap_ci_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, n_jobs=n_jobs, confidence_level=confidence_level, method=ci_method, point_estimates=ate_hat, bootstrap_models=bootstrap_models, random_state=random_state)

        results_add = pd.DataFrame({
            "pci_method": np.repeat(key, repeats=len(a_list)), 
            "a": a_list, 
            "mean_hat": ate_hat, 
            "bootstrap_std": bootstrap_std, 
            "bootstrap_ci_lower_bound": bootstrap_ci[:, 0], 
            "bootstrap_ci_upper_bound": bootstrap_ci[:, 1]
        })
        results = pd.concat([results, results_add], ignore_index=True)

    return results