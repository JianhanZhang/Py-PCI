'''Test the correctness of the estimated mean potential outcome and ATE from P2SLS.'''

import pytest
import numpy as np
from tests.utils import (
    generate_data, 
    construct_features_stage1_simple, 
    construct_features_stage2_simple, 
    construct_features_stage1_onehot, 
    construct_features_stage2_onehot, 
    construct_features_stage1_interaction, 
    construct_features_stage2_interaction
    )
from src.py_pci.p2sls import Proximal2SLS

@pytest.mark.parametrize(
    "mode, a_list, true_mean, treatment_type, construct_features_stage1, construct_features_stage2", 
    [
        ("binary_a", [0, 1], [0, 1], "binary", construct_features_stage1_simple, construct_features_stage2_simple), 
        ("polytomous_a", [0, 1, 2], [0, 2, 5], "polytomous", construct_features_stage1_onehot, construct_features_stage2_onehot), 
        ("continuous_a", [-1, 0, 1, 3], [-1, 0, 1, 3], "continuous", construct_features_stage1_simple, construct_features_stage2_simple), 
        ("no_x", [0, 1], [0, 1], "binary", construct_features_stage1_simple, construct_features_stage2_simple), 
        ("binary_a", [0, 1], [0, 1], "binary", construct_features_stage1_interaction, construct_features_stage2_interaction)
    ]
)
def test_correctness_p2sls_mean(mode, a_list, true_mean, treatment_type, construct_features_stage1, construct_features_stage2):
    y, a, z, w, x = generate_data(mode=mode, n=10000, random_state=607)
    model = Proximal2SLS(treatment_type=treatment_type, construct_features_stage1=construct_features_stage1, construct_features_stage2=construct_features_stage2)
    model.fit(y=y, a=a, z=z, w=w, x=x)
    mean_hat = model.estimate_mean(a_list=a_list)
    assert(np.allclose(mean_hat, true_mean, atol=0.1, rtol=0))

@pytest.mark.parametrize(
    "mode, a0_list, a1_list, true_ate, treatment_type, construct_features_stage1, construct_features_stage2", 
    [
        ("binary_a", [0], [1], [1], "binary", construct_features_stage1_simple, construct_features_stage2_simple), 
        ("polytomous_a", [0, 0, 1], [1, 2, 2], [2, 5, 3], "polytomous", construct_features_stage1_onehot, construct_features_stage2_onehot), 
        ("continuous_a", [-1, 0], [1, 3], [2, 3], "continuous", construct_features_stage1_simple, construct_features_stage2_simple), 
        ("no_x", [0], [1], [1], "binary", construct_features_stage1_simple, construct_features_stage2_simple), 
        ("binary_a", [0], [1], [1], "binary", construct_features_stage1_interaction, construct_features_stage2_interaction)
    ]
)
def test_correctness_p2sls_ate(mode, a0_list, a1_list, true_ate, treatment_type, construct_features_stage1, construct_features_stage2):
    y, a, z, w, x = generate_data(mode=mode, n=10000, random_state=607)
    model = Proximal2SLS(treatment_type=treatment_type, construct_features_stage1=construct_features_stage1, construct_features_stage2=construct_features_stage2)
    model.fit(y=y, a=a, z=z, w=w, x=x)
    ate_hat = model.estimate_ate(a0_list=a0_list, a1_list=a1_list)
    assert(np.allclose(ate_hat, true_ate, atol=0.1, rtol=0))