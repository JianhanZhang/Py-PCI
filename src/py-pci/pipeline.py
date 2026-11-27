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
                     confidence_level=0.95, 
                     ci_method="percentile", 
                     random_state=None):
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
        bootstrap_models = value.bootstrap_models(n_bootstrap=n_bootstrap, random_state=random_state)
        bootstrap_std = value.bootstrap_std_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        bootstrap_ci = value.bootstrap_ci_for_ate(a0_list=a0_list, a1_list=a1_list, n_bootstrap=n_bootstrap, confidence_level=confidence_level, method=ci_method, point_estimates=ate_hat, bootstrap_models=bootstrap_models, random_state=random_state)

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
                                  n_bootstrap=500, 
                                  confidence_level=0.95, 
                                  ci_method="percentile", 
                                  random_state=None):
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
        bootstrap_models = value.bootstrap_models(n_bootstrap=n_bootstrap, random_state=random_state)
        bootstrap_std = value.bootstrap_std_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, bootstrap_models=bootstrap_models, random_state=random_state)
        bootstrap_ci = value.bootstrap_ci_for_mean(a_list=a_list, n_bootstrap=n_bootstrap, confidence_level=confidence_level, method=ci_method, point_estimates=ate_hat, bootstrap_models=bootstrap_models, random_state=random_state)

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