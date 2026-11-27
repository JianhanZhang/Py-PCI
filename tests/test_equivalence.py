'''Implement tests for the numerical equivalence of Proximal2SLS and ProximalGMM.'''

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
from src.py_pci.p2sls import Proximal2SLS
from src.py_pci.pgmm import ProximalGMM

@pytest.mark.parametrize(
    "weighting_type",
    ["identity", "2sls", "optimal"]
)
@pytest.mark.parametrize(
    "mode, treatment_type, construct_zax, construct_wax", 
    [
        ("binary_a", "binary", construct_zax_simple, construct_wax_simple), 
        ("polytomous_a", "polytomous", construct_zax_onehot, construct_wax_onehot), 
        ("continuous_a", "continuous", construct_zax_simple, construct_wax_simple), 
        ("no_x", "binary", construct_zax_simple, construct_wax_simple), 
        ("binary_a", "binary", construct_zax_interaction, construct_wax_interaction), 
        ("overidentified", "binary", construct_zax_simple, construct_wax_simple)
    ]
)
def test_equivalence_bridge_coef(mode, treatment_type, weighting_type, construct_zax, construct_wax):
    if mode == "overidentified" and weighting_type != "2sls":
        pytest.skip("Equivalence is not guaranteed under overidentification.")

    y, a, z, w, x = generate_data(mode=mode, n=10000, random_state=607)

    model_p2sls = Proximal2SLS(treatment_type=treatment_type, construct_features_stage1=construct_zax, construct_features_stage2=construct_wax)
    model_p2sls.fit(y=y, a=a, z=z, w=w, x=x)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)

    assert(np.allclose(model_p2sls.theta_hat, model_pgmm.theta_hat))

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
        ("overidentified", [0, 1], "binary", construct_zax_simple, construct_wax_simple)
    ]
)
def test_equivalence_mean(mode, a_list, treatment_type, weighting_type, construct_zax, construct_wax):
    if mode == "overidentified" and weighting_type != "2sls":
        pytest.skip("Equivalence is not guaranteed under overidentification.")

    y, a, z, w, x = generate_data(mode=mode, n=10000, random_state=607)

    model_p2sls = Proximal2SLS(treatment_type=treatment_type, construct_features_stage1=construct_zax, construct_features_stage2=construct_wax)
    model_p2sls.fit(y=y, a=a, z=z, w=w, x=x)
    mean_hat_p2sls = model_p2sls.estimate_mean(a_list=a_list)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)
    mean_hat_pgmm = model_pgmm.estimate_mean(a_list=a_list)

    assert(np.allclose(mean_hat_p2sls, mean_hat_pgmm))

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
        ("overidentified", [0], [1], "binary", construct_zax_simple, construct_wax_simple)
    ]
)
def test_equivalence_ate(mode, a0_list, a1_list, treatment_type, weighting_type, construct_zax, construct_wax):
    if mode == "overidentified" and weighting_type != "2sls":
        pytest.skip("Equivalence is not guaranteed under overidentification.")

    y, a, z, w, x = generate_data(mode=mode, n=10000, random_state=607)

    model_p2sls = Proximal2SLS(treatment_type=treatment_type, construct_features_stage1=construct_zax, construct_features_stage2=construct_wax)
    model_p2sls.fit(y=y, a=a, z=z, w=w, x=x)
    ate_hat_p2sls = model_p2sls.estimate_ate(a0_list=a0_list, a1_list=a1_list)
    
    model_pgmm = ProximalGMM(treatment_type=treatment_type, weighting_type=weighting_type, construct_features=construct_wax, construct_instrument=construct_zax)
    model_pgmm.fit(y=y, a=a, z=z, w=w, x=x)
    ate_hat_pgmm = model_pgmm.estimate_ate(a0_list=a0_list, a1_list=a1_list)
    
    assert(np.allclose(ate_hat_p2sls, ate_hat_pgmm))