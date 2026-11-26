import numpy as np
from scipy.stats import norm


def bootstrap_variance(bootstrap_estimates):
    return np.var(bootstrap_estimates, ddof=1, axis=1)


def bootstrap_se(bootstrap_estimates):
    return np.std(bootstrap_estimates, ddof=1, axis=1)


def bootstrap_ci(
    bootstrap_estimates,
    point_estimates=None,
    confidence_level=0.95,
    method="percentile"
):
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