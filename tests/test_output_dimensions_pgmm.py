'''Implement tests for the output dimensions of ProximalGMM.'''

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

@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
)
@pytest.mark.parametrize(
    "mode, treatment_type, construct_zax, construct_wax, num_coef", 
    [
        ("binary_a", "binary", construct_zax_simple, construct_wax_simple, 4), 
        ("polytomous_a", "polytomous", construct_zax_onehot, construct_wax_onehot, 5), 
        ("continuous_a", "continuous", construct_zax_simple, construct_wax_simple, 4), 
        ("no_x", "binary", construct_zax_simple, construct_wax_simple, 3), 
        ("binary_a", "binary", construct_zax_interaction, construct_wax_interaction, 5), 
        ("overidentified", "binary", construct_zax_simple, construct_wax_simple, 4)
    ]
)
def test_output_dimensions_pgmm_bridge(mode, treatment_type, weighting_type, construct_zax, construct_wax, num_coef):
    y, a, z, w, x = generate_data(mode=mode, n=100, random_state=607)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)
    bridge_pgmm = model_pgmm.predict_bridge(w=w, a=a, x=x)

    assert(model_pgmm.theta_hat.shape == (num_coef,))
    assert(bridge_pgmm.shape == (len(y),))

@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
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
        ("binary_a", [0], "binary", construct_zax_simple, construct_wax_simple), 
        ("polytomous_a", [0], "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", [0], "continuous", construct_zax_simple, construct_wax_simple), 
        ("no_x", [0], "binary", construct_zax_simple, construct_wax_simple), 
        ("binary_a", [0], "binary", construct_zax_interaction, construct_wax_interaction), 
        ("overidentified", [0], "binary", construct_zax_simple, construct_wax_simple)
    ]
)
def test_output_dimensions_pgmm_mean_estimation(mode, a_list, treatment_type, weighting_type, construct_zax, construct_wax):
    y, a, z, w, x = generate_data(mode=mode, n=100, random_state=607)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)
    mean_hat_pgmm = model_pgmm.estimate_mean(a_list=a_list)

    assert(mean_hat_pgmm.shape == (len(a_list),))

@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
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
        ("polytomous_a", [0], [1], "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", [-1], [1], "continuous", construct_zax_simple, construct_wax_simple), 
    ]
)
def test_outpout_dimension_pgmm_ate_estimation(mode, a0_list, a1_list, treatment_type, weighting_type, construct_zax, construct_wax):
    y, a, z, w, x = generate_data(mode=mode, n=100, random_state=607)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)
    ate_hat_pgmm = model_pgmm.estimate_ate(a0_list=a0_list, a1_list=a1_list)
    
    assert(ate_hat_pgmm.shape == (len(a0_list),))

@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
)
@pytest.mark.parametrize(
    "ci_method",
    ["percentile", "normal"]
)
@pytest.mark.parametrize(
    "n_bootstrap", 
    [50]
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
        ("binary_a", [0], "binary", construct_zax_simple, construct_wax_simple), 
        ("polytomous_a", [0], "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", [0], "continuous", construct_zax_simple, construct_wax_simple), 
        ("no_x", [0], "binary", construct_zax_simple, construct_wax_simple), 
        ("binary_a", [0], "binary", construct_zax_interaction, construct_wax_interaction), 
        ("overidentified", [0], "binary", construct_zax_simple, construct_wax_simple)
    ]
)
def test_output_dimensions_pgmm_mean_inference(mode, a_list, treatment_type, weighting_type, construct_zax, construct_wax, n_bootstrap, ci_method):
    y, a, z, w, x = generate_data(mode=mode, n=100, random_state=607)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)
    bootstrap_models = model_pgmm.bootstrap_models(n_bootstrap=n_bootstrap, random_state=607)
    mean_variance_pgmm = model_pgmm.bootstrap_variance_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    mean_std_pgmm = model_pgmm.bootstrap_std_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    mean_ci_pgmm = model_pgmm.bootstrap_ci_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, method=ci_method)

    assert(len(bootstrap_models) == n_bootstrap)
    assert(mean_variance_pgmm.shape == (len(a_list),))
    assert(mean_std_pgmm.shape == (len(a_list),))
    assert(mean_ci_pgmm.shape == (len(a_list), 2))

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
        ("polytomous_a", [0], [1], "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", [-1], [1], "continuous", construct_zax_simple, construct_wax_simple), 
    ]
)
def test_outpout_dimension_pgmm_ate_inference(mode, a0_list, a1_list, treatment_type, weighting_type, construct_zax, construct_wax, n_bootstrap, ci_method):
    y, a, z, w, x = generate_data(mode=mode, n=100, random_state=607)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)
    bootstrap_models = model_pgmm.bootstrap_models(n_bootstrap=n_bootstrap, random_state=607)
    ate_variance_pgmm = model_pgmm.bootstrap_variance_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    ate_std_pgmm = model_pgmm.bootstrap_std_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
    ate_ci_pgmm = model_pgmm.bootstrap_ci_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, method=ci_method)

    assert(len(bootstrap_models) == n_bootstrap)
    assert(ate_variance_pgmm.shape == (len(a0_list),))
    assert(ate_std_pgmm.shape == (len(a0_list),))
    assert(ate_ci_pgmm.shape == (len(a0_list), 2))