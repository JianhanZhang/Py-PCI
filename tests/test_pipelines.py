'''Implement tests for the workflow pipelines.'''

import pytest
import numpy as np
import pandas as pd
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
from src.py_pci.pipeline import run_ate_pipeline, run_potential_outcome_pipeline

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
def test_ate_pipeline(mode, a0_list, a1_list, treatment_type, construct_zax, construct_wax, n_bootstrap, ci_method):
    y, a, z, w, x = generate_data(mode=mode, n=500, random_state=607)

    pci_methods = {
        "P2SLS": Proximal2SLS(treatment_type=treatment_type, construct_features_stage1=construct_zax, construct_features_stage2=construct_wax),
        "GMM_identity": ProximalGMM(treatment_type=treatment_type, weighting_type="identity", construct_features=construct_wax, construct_instrument=construct_zax),
        "GMM_2sls": ProximalGMM(treatment_type=treatment_type, weighting_type="2sls", construct_features=construct_wax, construct_instrument=construct_zax),
        "GMM_optimal": ProximalGMM(treatment_type=treatment_type, weighting_type="optimal", construct_features=construct_wax, construct_instrument=construct_zax)
    }

    confidence_level = 0.95

    results = run_ate_pipeline(a0_list=a0_list, a1_list=a1_list, pci_methods=pci_methods, outcome=y, treatment=a, nce=z, nco=w, covariates=x, n_bootstrap=n_bootstrap, confidence_level=confidence_level, ci_method=ci_method, random_state=607)

    assert isinstance(results, pd.DataFrame)
    assert results.shape == (len(pci_methods) * len(a0_list), 7)
    assert list(results.columns) == [
        "pci_method",
        "a0",
        "a1",
        "ate_hat",
        "bootstrap_std",
        "bootstrap_ci_lower_bound",
        "bootstrap_ci_upper_bound"
    ]
    assert set(results["pci_method"]) == set(pci_methods.keys())

    for method_name, model in pci_methods.items():
        model.fit(y=y, a=a, z=z, w=w, x=x)

        bootstrap_models = model.bootstrap_models(n_bootstrap=n_bootstrap, random_state=607)

        ate_ref = model.estimate_ate(a0_list=a0_list, a1_list=a1_list)
        std_ref = model.bootstrap_std_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
        ci_ref = model.bootstrap_ci_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, confidence_level=confidence_level, method=ci_method)

        results_method = results[results["pci_method"] == method_name]

        assert len(results_method) == len(a0_list)
        assert np.array_equal(results_method["a0"].to_numpy(), a0_list)
        assert np.array_equal(results_method["a1"].to_numpy(), a1_list)

        assert np.allclose(results_method["ate_hat"].to_numpy(), ate_ref)
        assert np.allclose(results_method["bootstrap_std"].to_numpy(), std_ref)
        assert np.allclose(results_method["bootstrap_ci_lower_bound"].to_numpy(), ci_ref[:, 0])
        assert np.allclose(results_method["bootstrap_ci_upper_bound"].to_numpy(), ci_ref[:, 1])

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
def test_potential_outcome_pipeline(mode, a_list, treatment_type, construct_zax, construct_wax, n_bootstrap, ci_method):
    y, a, z, w, x = generate_data(mode=mode, n=500, random_state=607)

    pci_methods = {
        "P2SLS": Proximal2SLS(treatment_type=treatment_type, construct_features_stage1=construct_zax, construct_features_stage2=construct_wax),
        "GMM_identity": ProximalGMM(treatment_type=treatment_type, weighting_type="identity", construct_features=construct_wax, construct_instrument=construct_zax),
        "GMM_2sls": ProximalGMM(treatment_type=treatment_type, weighting_type="2sls", construct_features=construct_wax, construct_instrument=construct_zax),
        "GMM_optimal": ProximalGMM(treatment_type=treatment_type, weighting_type="optimal", construct_features=construct_wax, construct_instrument=construct_zax)
    }

    confidence_level = 0.95

    results = run_potential_outcome_pipeline(a_list=a_list, pci_methods=pci_methods, outcome=y, treatment=a, nce=z, nco=w, covariates=x, n_bootstrap=n_bootstrap, confidence_level=confidence_level, ci_method=ci_method, random_state=607)

    assert isinstance(results, pd.DataFrame)
    assert results.shape == (len(pci_methods) * len(a_list), 6)
    assert list(results.columns) == [
        "pci_method",
        "a",
        "mean_hat",
        "bootstrap_std",
        "bootstrap_ci_lower_bound",
        "bootstrap_ci_upper_bound"
    ]
    assert set(results["pci_method"]) == set(pci_methods.keys())

    for method_name, model in pci_methods.items():
        model.fit(y=y, a=a, z=z, w=w, x=x)

        bootstrap_models = model.bootstrap_models(n_bootstrap=n_bootstrap, random_state=607)

        mean_ref = model.estimate_mean(a_list=a_list)
        std_ref = model.bootstrap_std_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models)
        ci_ref = model.bootstrap_ci_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, confidence_level=confidence_level, method=ci_method)

        results_method = results[results["pci_method"] == method_name]

        assert len(results_method) == len(a_list)
        assert np.array_equal(results_method["a"].to_numpy(), a_list)

        assert np.allclose(results_method["mean_hat"].to_numpy(), mean_ref)
        assert np.allclose(results_method["bootstrap_std"].to_numpy(), std_ref)
        assert np.allclose(results_method["bootstrap_ci_lower_bound"].to_numpy(), ci_ref[:, 0])
        assert np.allclose(results_method["bootstrap_ci_upper_bound"].to_numpy(), ci_ref[:, 1])