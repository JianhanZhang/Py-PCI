'''Implement code for data-generating mechanism used for testing.'''
import numpy as np
from scipy.special import expit, softmax

def generate_data(mode, n=1000, random_state=None):
    if mode == "binary_a":
        rng = np.random.default_rng(random_state)
        u = rng.normal(0, 1, size=(n, 1))
        e_x = rng.uniform(-1, 1, size=(n, 1))
        x = u + e_x
        prob_a = expit(-(x + u))
        a = rng.binomial(1, prob_a, size=(n, 1))
        e_z = rng.normal(0, 1, size=(n, 1))
        z = x + 0.5 * u + 0.1 * e_z
        e_w = rng.normal(0, 1, size=(n, 1))
        w = x + 0.5 * u + 0.1 * e_w
        e_y = rng.normal(0, 1, size=(n, 1))
        y = a + x + w + u + 0.2 * e_y
    elif mode == "polytomous_a":
        rng = np.random.default_rng(random_state)
        u = rng.normal(0, 1, size=(n, 1))
        e_x = rng.uniform(-1, 1, size=(n, 1))
        x = u + e_x
        logits = np.column_stack([np.zeros(n), x + u, -x - u])
        prob_a = softmax(logits, axis=1)
        a = np.sum(rng.uniform(0, 1, size=(n, 1)) > np.cumsum(prob_a, axis=1)[:, :-1],
            axis=1,
            keepdims=True
        )
        e_z = rng.normal(0, 1, size=(n, 1))
        z = x + 0.5 * u + 0.1 * e_z
        e_w = rng.normal(0, 1, size=(n, 1))
        w = x + 0.5 * u + 0.1 * e_w
        e_y = rng.normal(0, 1, size=(n, 1))
        y = 2 * (a == 1) + 5 * (a == 2) + x + w + u + 0.2 * e_y
    elif mode == "continuous_a":
        rng = np.random.default_rng(random_state)
        u = rng.normal(0, 1, size=(n, 1))
        e_x = rng.uniform(-1, 1, size=(n, 1))
        x = u + e_x
        e_z = rng.normal(0, 1, size=(n, 1))
        z = x + 0.5 * u + 0.1 * e_z
        e_a = rng.normal(0, 1, size=(n, 1))
        a = 0.5 * x + 0.5 * u + 0.5 * z + e_a
        e_w = rng.normal(0, 1, size=(n, 1))
        w = x + 0.5 * u + 0.1 * e_w
        e_y = rng.normal(0, 1, size=(n, 1))
        y = a + x + w + u + 0.2 * e_y
    elif mode == "no_x":
        rng = np.random.default_rng(random_state)
        u = rng.normal(0, 1, size=(n, 1))
        prob_a = expit(-u)
        a = rng.binomial(1, prob_a, size=(n, 1))
        e_z = rng.normal(0, 1, size=(n, 1))
        z = 0.5 * u + 0.1 * e_z
        e_w = rng.normal(0, 1, size=(n, 1))
        w = 0.5 * u + 0.1 * e_w
        e_y = rng.normal(0, 1, size=(n, 1))
        y = a + w + u + 0.2 * e_y
        x = None
    elif mode == "overidentified":
        rng = np.random.default_rng(random_state)
        u = rng.normal(0, 1, size=(n, 1))
        e_x = rng.uniform(-1, 1, size=(n, 1))
        x = u + e_x
        prob_a = expit(-(x + u))
        a = rng.binomial(1, prob_a, size=(n, 1))
        e_z1 = rng.normal(0, 1, size=(n, 1))
        e_z2 = rng.normal(0, 1, size=(n, 1))
        z1 = x + 0.5 * u + 0.1 * e_z1
        z2 = x + u + 0.2 * e_z2
        z = np.column_stack((z1, z2))
        e_w = rng.normal(0, 1, size=(n, 1))
        w = x + 0.5 * u + 0.1 * e_w
        e_y = rng.normal(0, 1, size=(n, 1))
        y = a + x + w + u + 0.2 * e_y
    else:
        raise ValueError("Invalid data generation mode.")

    return y.ravel(), a.ravel(), z, w, x

def construct_wax_simple(w, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), w, a, x))
    else:
        return np.column_stack((np.ones(len(a)), w, a))

def construct_zax_simple(z, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), z, a, x))
    else:
        return np.column_stack((np.ones(len(a)), z, a))

def construct_wax_onehot(w, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), w, a==1, a==2, x))
    else:
        return np.column_stack((np.ones(len(a)), w, a==1, a==2))

def construct_zax_onehot(z, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), z, a==1, a==2, x))
    else:
        return np.column_stack((np.ones(len(a)), z, a==1, a==2))

def construct_wax_interaction(w, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), w, a, x, w*a[:, None]))
    else:
        return np.column_stack((np.ones(len(a)), w, a, w*a[:, None]))

def construct_zax_interaction(z, a, x=None):
    if x is not None:
        return np.column_stack((np.ones(len(a)), z, a, x, z*a[:, None]))
    else:
        return np.column_stack((np.ones(len(a)), z, a, z*a[:, None]))

