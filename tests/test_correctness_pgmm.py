'''Test the correctness of the estimated mean potential outcome and ATE from ProximalGMM.'''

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
    "mode, a_list, true_mean, treatment_type, construct_instrument, construct_features", 
    [
        ("binary_a", [0, 1], [0, 1], "binary", construct_zax_simple, construct_wax_simple), 
        ("polytomous_a", [0, 1, 2], [0, 2, 5], "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", [-1, 0, 1, 3], [-1, 0, 1, 3], "continuous", construct_zax_simple, construct_wax_simple), 
        ("no_x", [0, 1], [0, 1], "binary", construct_zax_simple, construct_wax_simple), 
        ("binary_a", [0, 1], [0, 1], "binary", construct_zax_interaction, construct_wax_interaction), 
        ("overidentified", [0, 1], [0, 1], "binary", construct_zax_simple, construct_wax_simple)
    ]
)
def test_correctness_pgmm_mean(mode, a_list, true_mean, treatment_type, weighting_type, construct_features, construct_instrument):
    y, a, z, w, x = generate_data(mode=mode, n=10000, random_state=607)
    model = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_features, construct_instrument=construct_instrument)
    model.fit(y=y, a=a, z=z, w=w, x=x)
    mean_hat = model.estimate_mean(a_list=a_list)
    assert(np.allclose(mean_hat, true_mean, atol=0.1, rtol=0))

@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
)
@pytest.mark.parametrize(
    "mode, a0_list, a1_list, true_ate, treatment_type, construct_instrument, construct_features", 
    [
        ("binary_a", [0], [1], [1], "binary", construct_zax_simple, construct_wax_simple), 
        ("polytomous_a", [0, 0, 1], [1, 2, 2], [2, 5, 3], "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", [-1, 0], [1, 3], [2, 3], "continuous", construct_zax_simple, construct_wax_simple), 
        ("no_x", [0], [1], [1], "binary", construct_zax_simple, construct_wax_simple), 
        ("binary_a", [0], [1], [1], "binary", construct_zax_interaction, construct_wax_interaction), 
        ("overidentified", [0], [1], [1], "binary", construct_zax_simple, construct_wax_simple)
    ]
)
def test_correctness_pgmm_ate(mode, a0_list, a1_list, true_ate, treatment_type, weighting_type, construct_features, construct_instrument):
    y, a, z, w, x = generate_data(mode=mode, n=10000, random_state=607)
    model = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_features, construct_instrument=construct_instrument)
    model.fit(y=y, a=a, z=z, w=w, x=x)
    ate_hat = model.estimate_ate(a0_list=a0_list, a1_list=a1_list)
    assert(np.allclose(ate_hat, true_ate, atol=0.1, rtol=0))