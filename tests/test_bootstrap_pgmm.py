'''Implement tests for the bootstrap correctness of ProximalGMM.'''

import pytest
import numpy as np
from tests.utils import (
    generate_data, 
    construct_zax_simple, 
    construct_wax_simple, 
    construct_zax_onehot, 
    construct_wax_onehot, 
    construct_zax_interaction, 
    construct_wax_interaction
    )
from src.py_pci.pgmm import ProximalGMM
from scipy.stats import norm

@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
)
@pytest.mark.parametrize(
    "n_bootstrap", 
    [50]
)
@pytest.mark.parametrize(
    "mode, treatment_type, construct_zax, construct_wax", 
    [
        ("binary_a", "binary", construct_zax_simple, construct_wax_simple), 
        ("polytomous_a", "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", "continuous", construct_zax_simple, construct_wax_simple), 
        ("no_x", "binary", construct_zax_simple, construct_wax_simple), 
        ("binary_a", "binary", construct_zax_interaction, construct_wax_interaction), 
        ("overidentified", "binary", construct_zax_simple, construct_wax_simple), 
    ]
)
def test_bootstrap_pgmm_resampling(mode, treatment_type, weighting_type, construct_zax, construct_wax, n_bootstrap):
    y, a, z, w, x = generate_data(mode=mode, n=500, random_state=607)

    model = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model.fit(y=y, a=a, z=z, w=w, x=x)
    theta_original = model.theta_hat.copy()

    original_data = {attr: getattr(model, attr).copy() if getattr(model, attr) is not None else None for attr in ["y", "a", "z", "w", "x"]}

    bootstrap_models = model.bootstrap_models(n_bootstrap=n_bootstrap, random_state=607)

    rng = np.random.default_rng(607)

    assert(len(bootstrap_models) == n_bootstrap)
    assert(len(set(map(id, bootstrap_models))) == n_bootstrap)

    for model_b in bootstrap_models:
        indices = rng.choice(500, size=500, replace=True)

        assert(type(model_b) is type(model))
        assert(model_b is not model)
        assert(model_b.treatment_type == model.treatment_type)
        assert(model_b.weighting_type == model.weighting_type)

        assert model_b.construct_instrument is construct_zax
        assert model_b.construct_features is construct_wax

        for attr in original_data:
            if original_data[attr] is None:
                assert getattr(model_b, attr) is None
            else:
                np.testing.assert_array_equal(getattr(model_b, attr), original_data[attr][indices])

    np.testing.assert_array_equal(model.theta_hat, theta_original)

    for attr in original_data:
        np.testing.assert_array_equal(getattr(model, attr), original_data[attr])


@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
)
@pytest.mark.parametrize(
    "n_bootstrap", 
    [50]
)
@pytest.mark.parametrize(
    "ci_method",
    ["percentile", "normal"]
)
@pytest.mark.parametrize(
    "mode, a0_list, a1_list, treatment_type, construct_zax, construct_wax", 
    [
        ("binary_a", [0], [1], "binary", construct_zax_simple, construct_wax_simple), 
        ("polytomous_a", [0, 0, 1], [1, 2, 2], "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", [-1, 0], [1, 3], "continuous", construct_zax_simple, construct_wax_simple), 
        ("no_x", [0], [1], "binary", construct_zax_simple, construct_wax_simple), 
        ("binary_a", [0], [1], "binary", construct_zax_interaction, construct_wax_interaction), 
        ("overidentified", [0], [1], "binary", construct_zax_simple, construct_wax_simple), 
    ]
)
def test_bootstrap_correctness_pgmm_ate_inference(mode, a0_list, a1_list, treatment_type, weighting_type, construct_zax, construct_wax, n_bootstrap, ci_method):
    y, a, z, w, x = generate_data(mode=mode, n=500, random_state=607)

    model = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model.fit(y=y, a=a, z=z, w=w, x=x)

    bootstrap_models = model.bootstrap_models(n_bootstrap=n_bootstrap, random_state=607)
    point_estimates = model.estimate_ate(a0_list=a0_list, a1_list=a1_list)
    bootstrap_estimates = np.array([model_b.estimate_ate(a0_list=a0_list, a1_list=a1_list) for model_b in bootstrap_models])

    variance_ref = np.var(bootstrap_estimates, axis=0, ddof=1)
    std_ref = np.sqrt(variance_ref)

    alpha = 0.05
    if ci_method == "percentile":
        ci_ref = np.quantile(bootstrap_estimates, [alpha / 2, 1 - alpha / 2], axis=0).T
    elif ci_method == "normal":
        critical_value = norm.ppf(1 - alpha / 2)
        ci_ref = np.column_stack((point_estimates - critical_value * std_ref, point_estimates + critical_value * std_ref))

    variance_hat = model.bootstrap_variance_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    std_hat = model.bootstrap_std_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    ci_hat = model.bootstrap_ci_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, method=ci_method, confidence_level=0.95)

    assert np.allclose(variance_hat, variance_ref)
    assert np.allclose(std_hat, std_ref)
    assert np.allclose(ci_hat, ci_ref)


@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
)
@pytest.mark.parametrize(
    "n_bootstrap",
    [50]
)
@pytest.mark.parametrize(
    "ci_method",
    ["percentile", "normal"]
)
@pytest.mark.parametrize(
    "mode, a_list, treatment_type, construct_zax, construct_wax",
    [
        ("binary_a", [0, 1], "binary", construct_zax_simple, construct_wax_simple),
        ("polytomous_a", [0, 1, 2], "polytomous", construct_zax_onehot, construct_wax_onehot),
        ("continuous_a", [-1, 0, 1, 3], "continuous", construct_zax_simple, construct_wax_simple),
        ("no_x", [0, 1], "binary", construct_zax_simple, construct_wax_simple),
        ("binary_a", [0, 1], "binary", construct_zax_interaction, construct_wax_interaction),
        ("overidentified", [0, 1], "binary", construct_zax_simple, construct_wax_simple),
    ]
)
def test_bootstrap_correctness_pgmm_mean_inference(mode, a_list, treatment_type, weighting_type, construct_zax, construct_wax, n_bootstrap, ci_method):
    y, a, z, w, x = generate_data(mode=mode, n=500, random_state=607)

    model = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model.fit(y=y, a=a, z=z, w=w, x=x)

    bootstrap_models = model.bootstrap_models(n_bootstrap=n_bootstrap, random_state=607)
    point_estimates = model.estimate_mean(a_list=a_list)
    bootstrap_estimates = np.array([model_b.estimate_mean(a_list=a_list) for model_b in bootstrap_models])

    variance_ref = np.var(bootstrap_estimates, axis=0, ddof=1)
    std_ref = np.sqrt(variance_ref)

    alpha = 0.05
    if ci_method == "percentile":
        ci_ref = np.quantile(bootstrap_estimates, [alpha / 2, 1 - alpha / 2], axis=0).T
    elif ci_method == "normal":
        critical_value = norm.ppf(1 - alpha / 2)
        ci_ref = np.column_stack((point_estimates - critical_value * std_ref, point_estimates + critical_value * std_ref))

    variance_hat = model.bootstrap_variance_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    std_hat = model.bootstrap_std_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    ci_hat = model.bootstrap_ci_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, method=ci_method, confidence_level=0.95)

    assert np.allclose(variance_hat, variance_ref)
    assert np.allclose(std_hat, std_ref)
    assert np.allclose(ci_hat, ci_ref)