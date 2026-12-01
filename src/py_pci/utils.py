"""Numerical summaries and confidence intervals for bootstrap estimates."""

import numpy as np
from scipy.stats import norm


def bootstrap_variance(bootstrap_estimates):
    """Compute bootstrap variance estimates for one or more estimands.

    Parameters
    ----------
    bootstrap_estimates : numpy.ndarray of shape (n_estimands, n_bootstrap)
        Bootstrap estimates, with rows corresponding to estimands and columns
        to bootstrap replications. Use at least two replications for variance
        or standard error estimation.

    Returns
    -------
    numpy.ndarray of shape (n_estimands,)
        Row-wise sample variance, computed with ``ddof=1``.
    """
    return np.var(bootstrap_estimates, ddof=1, axis=1)


def bootstrap_se(bootstrap_estimates):
    """Compute bootstrap standard error estimates for one or more estimands.

    Parameters
    ----------
    bootstrap_estimates : numpy.ndarray of shape (n_estimands, n_bootstrap)
        Bootstrap estimates, with rows corresponding to estimands and columns
        to bootstrap replications. Use at least two replications for variance
        or standard error estimation.

    Returns
    -------
    numpy.ndarray of shape (n_estimands,)
        Row-wise sample standard deviation, computed with ``ddof=1``.
    """
    return np.std(bootstrap_estimates, ddof=1, axis=1)


def bootstrap_ci(
    bootstrap_estimates,
    point_estimates=None,
    confidence_level=0.95,
    method="percentile"
):
    """Construct pointwise confidence intervals from bootstrap estimates.

    Parameters
    ----------
    bootstrap_estimates : numpy.ndarray of shape (n_estimands, n_bootstrap)
        Bootstrap estimates, with rows corresponding to estimands and columns
        to bootstrap replications. Use at least two replications for variance
        or standard error estimation.
    point_estimates : numpy.ndarray of shape (n_estimands,) or None, optional
        Original estimates, in the same order as the bootstrap estimate rows.
        Required for the normal method and ignored for percentile intervals.
    confidence_level : float, default=0.95
        Nominal confidence level, strictly between 0 and 1.
    method : {"percentile", "normal"}, default="percentile"
        Interval construction method. The percentile method uses the lower
        and upper empirical bootstrap quantiles. The normal method uses the
        original point estimate plus or minus a standard normal critical
        value times the bootstrap standard error.

    Returns
    -------
    numpy.ndarray of shape (n_estimands, 2)
        Lower and upper confidence interval endpoints in columns 0 and 1,
        respectively.

    Raises
    ------
    ValueError
        If the confidence level is not strictly between 0 and 1, the method
        is unsupported, or original point estimates are missing for the
        normal method.

    Notes
    -----
    For confidence level ``1 - alpha``, percentile intervals use the
    ``alpha / 2`` and ``1 - alpha / 2`` empirical quantiles. Normal intervals
    are centered on the original point estimates and use the sample standard
    deviation of bootstrap estimates and a standard normal critical value.
    The intervals are pointwise rather than simultaneous. This function
    summarizes supplied bootstrap estimates; it does not generate resamples,
    fit models, or check all input shapes and finite values.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    alpha = 1 - confidence_level

    if method == "percentile":
        return np.quantile(bootstrap_estimates, [alpha / 2, 1 - alpha / 2], axis=1).T

    elif method == "normal":
        if point_estimates is None:
            raise ValueError("Original point estimate is required for the 'normal' method.")

        se = bootstrap_se(bootstrap_estimates)
        z = norm.ppf(1 - alpha / 2)

        return np.column_stack((point_estimates - z * se, point_estimates + z * se))

    else:
        raise ValueError("Invalid confidence interval method.")